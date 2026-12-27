// The cuDSS session of a solve tape: creation, phases, release.

#include "kernels.hpp"
#include "solver.hpp"

namespace grakone {

void check_cudss(cudssStatus_t status, const char* operation) {
  if (status == CUDSS_STATUS_SUCCESS) return;
  std::ostringstream message;
  message << operation << " failed";
  if (status == CUDSS_STATUS_ALLOC_FAILED) message << " (out of memory)";
  message << " with cuDSS status "
          << static_cast<int>(status);
  throw std::runtime_error(message.str());
}

int cudss_loaded_version() {
  int major = 0, minor = 0, patch = 0;
  check_cudss(cudssGetProperty(MAJOR_VERSION, &major), "cudss version");
  check_cudss(cudssGetProperty(MINOR_VERSION, &minor), "cudss version");
  check_cudss(cudssGetProperty(PATCH_LEVEL, &patch), "cudss version");
  return major * 10000 + minor * 100 + patch;
}

// The numeric values of cudssConfigParam_t and cudssPivotType_t can move from
// one cuDSS release to the next. A library of another minor version than these
// headers would take an option below for a different one and report success.
void require_compiled_cudss() {
  static const int loaded = cudss_loaded_version();
  TORCH_CHECK(loaded / 100 == CUDSS_VERSION / 100,
              "Grakone was compiled against cuDSS ", CUDSS_VERSION,
              " but loaded cuDSS ", loaded,
              "; rebuild the extension against the installed cuDSS");
}

cudaDataType_t value_type(const torch::Tensor& tensor) {
  if (tensor.scalar_type() == torch::kFloat64) return CUDA_R_64F;
  if (tensor.scalar_type() == torch::kFloat32) return CUDA_R_32F;
  throw std::invalid_argument(
      "cuDSS values must use float32 or float64");
}

std::shared_ptr<Program> require_program(
    std::shared_ptr<Program> program) {
  TORCH_CHECK(program != nullptr, "solve tape needs a program");
  return program;
}

// keep_session: take over the cuDSS session an earlier tape left with the
// pattern, and leave this one for the next. Otherwise the tape analyses
// anew and frees everything, as tapes created from Python do.
SolveTape::SolveTape(std::shared_ptr<Program> program,
                     torch::Tensor values,
                     int64_t batch_size,
                     int64_t refinement_steps,
                     double pivot_epsilon,
                     bool keep_session)
    : program_(require_program(std::move(program))),
      row_offsets_(program_->row_offsets()),
      column_indices_(program_->column_indices()),
      values_(std::move(values)),
      dimension_(program_->dimension()),
      batch_size_(batch_size),
      device_index_(values_.get_device()),
      value_type_(value_type(values_)) {
  TORCH_CHECK(values_.is_cuda(), "values must be a CUDA tensor");
  TORCH_CHECK(values_.is_contiguous(), "values must be contiguous");
  TORCH_CHECK(program_->device_index() == device_index_,
              "all cuDSS tensors must be on one CUDA device");
  TORCH_CHECK(dimension_ > 0 && batch_size_ > 0,
              "dimension and batch_size must be positive");
  TORCH_CHECK(row_offsets_.numel() == dimension_ + 1,
              "row_offsets length does not match dimension");
  TORCH_CHECK(values_.dim() == 2 && values_.size(0) == batch_size_,
              "values must have shape (batch_size, nnz)");
  TORCH_CHECK(values_.size(1) == column_indices_.numel(),
              "values nnz does not match column_indices");
  TORCH_CHECK(refinement_steps >= 0,
              "refinement_steps must be nonnegative");
  TORCH_CHECK(pivot_epsilon >= 0.0,
              "pivot_epsilon must be nonnegative");
  keep_session_ = keep_session;

  c10::cuda::CUDAGuard guard(device_index_);
  create(refinement_steps, pivot_epsilon);
}


void SolveTape::create(int64_t refinement_steps, double pivot_epsilon) {
  // Also called on a live tape when switching to the spectral pattern.
  // A failed allocation anywhere in setup must not publish a partial session.
  session_reusable_ = false;
  require_compiled_cudss();
  session_pattern_ = spectral_ ? spectral_ : program_;
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(device_index_).stream();
  session_ = session_pattern_->take_session(
      keep_session_, stream, batch_size_, value_type_,
      pivot_epsilon);
  const bool analyzed = session_ != nullptr;
  if (analyzed) {
    // Same index arrays, owned by the pattern; only the values are new.
    cudss(cudssMatrixSetValues(session_->matrix, values_.data_ptr()),
          "cudss rebind KKT values");
    // The previous owner may have set its own for the adjoint solves.
    cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_IR_TOL,
                         &session_->refinement_tolerance,
                         sizeof(session_->refinement_tolerance)),
          "cudss restore refinement tolerance");
  } else {
    session_ = std::make_unique<CudssSession>();
    session_->device = device_index_;
    session_->stream = stream;
    session_->batch_size = batch_size_;
    session_->value_type = value_type_;
    session_->pivot_epsilon = pivot_epsilon;
    cudss(cudssCreate(&session_->handle), "cudss create");
    // The analysis below binds the data object to this stream for good.
    cudss(cudssSetStream(session_->handle, stream), "cudss set stream");
    cudss(cudssConfigCreate(&session_->config), "cudss config create");
    size_t tolerance_size = 0;
    cudss(cudssConfigGet(session_->config, CUDSS_CONFIG_IR_TOL,
                         &session_->refinement_tolerance,
                         sizeof(session_->refinement_tolerance),
                         &tolerance_size),
          "cudss get refinement tolerance");

    int batch = static_cast<int>(batch_size_);
    cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_UBATCH_SIZE,
                         &batch, sizeof(batch)),
          "cudss set uniform batch size");
    int batch_index = -1;
    cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_UBATCH_INDEX,
                         &batch_index, sizeof(batch_index)),
          "cudss set uniform batch index");
    // The search for a symmetric indefinite matrix under nested dissection.
    // The default, AUTO, would choose Bunch-Kaufman instead.
    int pivot = CUDSS_PIVOT_DIAGONAL;
    // A uniform batch cannot use matching, so leaving the default on would
    // make a batch of one differ from every other size.
    int matching = CUDSS_MATCHING_ALG_NONE;
    cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_MATCHING_ALG,
                         &matching, sizeof(matching)),
          "cudss disable matching");
    cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_PIVOT_TYPE,
                         &pivot, sizeof(pivot)),
          "cudss set pivoting");
    cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_PIVOT_EPSILON,
                         &pivot_epsilon, sizeof(pivot_epsilon)),
          "cudss set pivot epsilon");
    cudss(cudssDataCreate(session_->handle, &session_->data),
          "cudss data create");
    cudss(cudssMatrixCreateCsr(
              &session_->matrix, dimension_, dimension_,
              column_indices_.numel(), row_offsets_.data_ptr(), nullptr,
              column_indices_.data_ptr(), values_.data_ptr(),
              CUDA_R_32I, CUDA_R_32I, value_type_, CUDSS_MTYPE_SYMMETRIC,
              CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO),
          "cudss create CSR matrix");
  }
  int ir_steps = static_cast<int>(refinement_steps);
  cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_IR_N_STEPS,
                       &ir_steps, sizeof(ir_steps)),
        "cudss set refinement steps");

  // The dense descriptors point to tensors this tape owns. A kept session
  // still has the pointers of its previous owner, whose tensors may be freed
  // by now.
  analysis_rhs_ = torch::zeros(
      {batch_size_, 1, dimension_}, values_.options());
  analysis_solution_ = torch::zeros_like(analysis_rhs_);
  auto& dense = descriptors(1);
  cudss(cudssMatrixSetValues(dense.rhs, analysis_rhs_.data_ptr()),
        "cudss set analysis rhs");
  cudss(cudssMatrixSetValues(dense.solution,
                             analysis_solution_.data_ptr()),
        "cudss set analysis solution");
  if (!analyzed) {
    execute(CUDSS_PHASE_ANALYSIS, dense, "cudss analysis");
    ++analyses_;
    int64_t estimates[16] = {};
    size_t written = 0;
    const auto status = cudssDataGet(
        session_->handle, session_->data, CUDSS_DATA_MEMORY_ESTIMATES,
        estimates, sizeof(estimates), &written);
    // cuDSS may have no estimate, but a failed allocation is an error.
    if (status == CUDSS_STATUS_ALLOC_FAILED) {
      check_cudss(status, "cudss memory estimate");
    } else if (status == CUDSS_STATUS_SUCCESS) {
      session_->device_bytes = std::max(estimates[0], estimates[1]);
    }
  }
  session_reusable_ = true;
}


// cuDSS runs on the analysis stream. When the caller uses another stream,
// check both waits here, not in a destructor that cannot propagate errors.
void SolveTape::execute(cudssPhase_t phase, const DenseDescriptors& dense,
                        const char* operation) {
  try {
    const auto current = at::cuda::getCurrentCUDAStream(device_index_);
    const bool foreign = current.stream() != session_->stream;
    if (foreign) current.synchronize();
    const auto status = cudssExecute(
        session_->handle, phase, session_->config, session_->data,
        session_->matrix, dense.solution, dense.rhs);
    if (foreign) c10::cuda::stream_synchronize(session_->stream);
    check_cudss(status, operation);
  } catch (...) {
    session_reusable_ = false;
    throw;
  }
}


DenseDescriptors& SolveTape::descriptors(int64_t nrhs) {
  auto found = session_->dense.find(nrhs);
  if (found != session_->dense.end()) return found->second;
  DenseDescriptors created;
  cudss(cudssMatrixCreateDn(&created.rhs, dimension_, nrhs,
                            dimension_, nullptr, value_type_,
                            CUDSS_LAYOUT_COL_MAJOR),
        "cudss create rhs descriptor");
  cudss(cudssMatrixCreateDn(&created.solution, dimension_, nrhs,
                            dimension_, nullptr, value_type_,
                            CUDSS_LAYOUT_COL_MAJOR),
        "cudss create solution descriptor");
  return session_->dense.emplace(nrhs, std::move(created)).first->second;
}


// Leave the analysis with its pattern for the next tape, unless this tape
// keeps none or a cuDSS call on it has failed; then it is freed.
void SolveTape::retire() noexcept {
  if (session_ && session_reusable_ && session_pattern_ && keep_session_) {
    session_pattern_->keep_session(std::move(session_));
  }
  session_.reset();
  session_pattern_.reset();
}

}  // namespace grakone
