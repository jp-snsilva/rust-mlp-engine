pub mod data;
pub mod math;
pub mod modules;
pub mod optim;
pub mod report;
pub mod train;

pub use data::{Data, DataMiniBatches};
pub use math::gen_rng::WeightsInit;
pub use modules::{Activations, AnyModule, Linear, Module, Sequential};
pub use optim::{Optimizer, adam::Adam, bgd::BGD, grad::Grad, loss::MSE};
pub use report::{EvaluationReport, ModelStats};
pub use train::Trainer;
