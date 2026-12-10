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
    pub m_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub m_b: Vec<f32>,
    pub v_b: Vec<f32>,
}

impl Layer{
    // here goes the functions that use the Layer struct

    pub fn new(activation_type: usize, in_size: usize, out_size: usize) -> Self{
        let mut rng = rand::rng();
        let w_len = in_size * out_size;
        // m_w, m_b, v_w, v_b -> ADAM 
        Self{
            activation_type,
            in_size,
            out_size,
            weights:  (0..out_size * in_size).map(|_| rng.random_range(-1.0..1.0)).collect(),
            biases: (0..out_size).map(|_| rng.random_range(-1.0..1.0)).collect(),
            dw: vec![0.0; w_len],
            db: vec![0.0; out_size],
            m_w: vec![0.0; w_len],
            v_w: vec![0.0; w_len],
            m_b: vec![0.0; out_size],
            v_b: vec![0.0; out_size],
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

    pub fn step_adam(&mut self, rate: f32, batch_size: f32, t: usize){
        let eps = 1e-8;
        let beta1: f32 = 0.9;
        let beta2: f32 =  0.999;

        let beta1_pwt = 1.0 - beta1.powi(t as i32);
        let beta2_pwt = 1.0 - beta2.powi(t as i32);

        for i in 0..self.weights.len(){
            let g = self.dw[i] / batch_size;

            self.m_w[i] = (beta1 * self.m_w[i]) + (1.0 - beta1) * g;
            self.v_w[i] = (beta2 * self.v_w[i]) + (1.0 - beta2) * (g * g);

            let m_hat = self.m_w[i] / beta1_pwt;
            let v_hat = self.v_w[i] / beta2_pwt;

            self.weights[i] -= rate * (m_hat / (v_hat.sqrt() + eps));
            self.dw[i] = 0.0;
        }

        for i in 0..self.biases.len(){
            let g = self.db[i] / batch_size;

            self.m_b[i] = (beta1 * self.m_b[i]) + (1.0 - beta1) * g;
            self.v_b[i] = (beta2 * self.v_b[i]) + (1.0 - beta2) * (g * g);

            let m_hat = self.m_b[i] / beta1_pwt;
            let v_hat = self.v_b[i] / beta2_pwt;

            self.biases[i] -= rate * (m_hat / (v_hat.sqrt() + eps));
            self.db[i] = 0.0;
        }
    }
}
