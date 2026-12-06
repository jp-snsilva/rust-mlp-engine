use super::activations::{sigmoid, dsigmoid};
use rand::prelude::*;

pub struct Layer{
    pub activation_type: usize,
    pub in_size: usize,
    pub out_size: usize,
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
    pub dw: Vec<f32>,
    pub db: Vec<f32>,
}

impl Layer{
    // here goes the functions that use the Layer struct

    pub fn new(activation_type: usize, in_size: usize, out_size: usize) -> Self{
        let mut rng = rand::rng();
        Self{
            activation_type,
            in_size,
            out_size,
            weights:  (0..out_size * in_size).map(|_| rng.random_range(-1.0..1.0)).collect(),
            biases: (0..out_size).map(|_| rng.random_range(-1.0..1.0)).collect(),
            dw: vec![0.0; out_size * in_size],
            db: vec![0.0; out_size]
        }
    }

    // &self is this layer

    pub fn forward(&self, inputs: &[f32]) -> Vec<f32>{
        let mut outputs = Vec::with_capacity(self.out_size);

        for i in 0..self.out_size{
            let mut z = self.biases[i];

            let start = i * self.in_size;
            let end = start + self.in_size;
            let n_weights = &self.weights[start..end];

            // z = W[x][y] * input[x] + bias;
            for j in 0..self.in_size{
                z += n_weights[j] * inputs[j];
            }

            outputs.push(sigmoid(z));
        }

        outputs
    }

    pub fn backward(&mut self, inputs: &[f32], outputs: &[f32], d_out: &[f32]) -> Vec<f32>{
        let mut d_in = vec![0.0; self.in_size];

        for i in 0..self.out_size{
            let dz = dsigmoid(outputs[i]) * d_out[i];

            self.db[i] += dz;

            for j in 0..self.in_size{
                let index = i * self.in_size + j;
                self.dw[index] += dz * inputs[j];
                d_in[j] += dz * self.weights[index];
            }

        }

        d_in
    }

    pub fn step(&mut self, rate: f32, batch_size: f32){
        for i in 0..self.weights.len(){
            self.weights[i] -= rate * (self.dw[i]/batch_size);
            self.dw[i] = 0.0;
        }

        for i in 0..self.biases.len(){
            self.biases[i] -= rate * (self.db[i]/batch_size);
            self.db[i] = 0.0;
        }
    }
}
