use crate::modules::Module;
use crate::math::activ_funct::{sigmoid, relu};

pub enum Activations{
    Relu,
    Sigmoid,
}

impl Module for Activations{
    fn forward(&self, inputs: &[f32]) -> Vec<f32>{
        inputs.iter().map(|&x| match self{
            Activations::Relu => relu(x),
            Activations::Sigmoid => sigmoid(x),
        }).collect()
    }
}
