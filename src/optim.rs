pub mod adam;
pub mod bgd;
pub mod grad;
pub mod loss;

use crate::modules::sequential::Sequential;
pub use bgd::*;
pub use grad::*;
pub use loss::*;

pub trait Optimizer {
    fn lr(&self) -> f32;
    fn set_lr(&mut self, lr: f32);
    fn step(&mut self, model: &mut Sequential, grad: &Grad);
}
