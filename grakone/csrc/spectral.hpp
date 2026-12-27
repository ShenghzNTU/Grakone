#pragma once

#include <torch/extension.h>

namespace grakone::spectral {

void update_risk(torch::Tensor max_risk, const torch::Tensor& eta,
                 const torch::Tensor& w, double epsilon);

// The rotation of all cones of one dimension. axis and eigen are computed for
// each solve; starts, slots, source and destination are index maps fixed by
// the sparsity pattern.
struct Frame {
  torch::Tensor starts, slots, source, destination;
  torch::Tensor axis, eigen;

  void assemble(const torch::Tensor& original, torch::Tensor values,
                const torch::Tensor& diagonal, const torch::Tensor& eta,
                const torch::Tensor& w, double epsilon) const;
  void transform(torch::Tensor vectors, torch::Tensor saved, bool inverse) const;
  void subtract_h(torch::Tensor output, const torch::Tensor& saved,
                  const torch::Tensor& border) const;
};

}  // namespace grakone::spectral
