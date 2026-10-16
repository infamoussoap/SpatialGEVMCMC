// Compile the original SpatialGEV model without changing its implementation.
#include <TMB.hpp>
#include "model_ab_spde.hpp"

template<class Type>
Type objective_function<Type>::operator() () {
  return model_ab_spde(this);
}
