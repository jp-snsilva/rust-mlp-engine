pub mod activations;
pub mod linear;
pub mod sequential;
pub use activations::*;
pub use linear::*;
pub use sequential::*;


pub trait Module{
    fn forward (&self, inputs: &[f32]) -> Vec<f32>;
}

pub enum AnyModule{
    Linear(Linear),
    Activation(Activations),
}

impl AnyModule{
    pub fn as_linear(&self) -> &Linear{
        match self{
            Self::Linear(linear) => linear,
            _ => panic!(""),
        }
    }

    pub fn as_mut_linear(&mut self) -> &mut Linear{
        match self{
            Self::Linear(linear) => linear,
            _ => panic!(""),
        }
    }
}

impl Module for AnyModule{
    fn forward(&self, inputs: &[f32]) -> Vec<f32>{
        match self{
            AnyModule::Linear(linear) => linear.forward(inputs),
            AnyModule::Activation(activation) => activation.forward(inputs),
        }
    }
}
