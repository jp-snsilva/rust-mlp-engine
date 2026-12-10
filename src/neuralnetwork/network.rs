use super::layer::Layer;
use super::activations::dcost;

pub struct Network{
    pub layers: Vec<Layer>,
    pub t: usize,
}

impl Network{

    pub fn new(layers_size: &[usize]) -> Self{
        let mut layers = Vec::with_capacity(layers_size.len()-1);

        for i in 0..layers_size.len()-1{
            let layer = Layer::new(1 ,layers_size[i], layers_size[i+1]);
            layers.push(layer);
        }

        Self {layers, t: 0}
    }

    pub fn predict(&self, input: &[f32]) -> Vec<f32>{

        let mut pred = input.to_vec();
        for layer in &self.layers{
            pred = layer.forward(&pred);
        }

        pred
    }

    pub fn train_batch(&mut self, batch: &[(&[f32], &[f32])], rate: f32){
        let batch_size = batch.len() as f32; //used for the .step

        for &(inputs, targets) in batch{

            let mut activations = Vec::with_capacity(self.layers.len() + 1);
            activations.push(inputs.to_vec());

            for layer in &self.layers{
                let next = layer.forward(&activations.last().unwrap());
                activations.push(next);
            }

            let pred = activations.last().unwrap();
            let mut d_out = Vec::with_capacity(pred.len());
            for i in 0..pred.len(){
                d_out.push(dcost(pred[i], targets[i]));
            }

            for l in (0..self.layers.len()).rev(){
                d_out = self.layers[l].backward(&activations[l], &activations[l+1], &d_out,);

            }
        }

        for layer in &mut self.layers{
            layer.step(rate, batch_size);
        }
    }

    pub fn train_batch_adam(&mut self, batch: &[(&[f32], &[f32])], rate: f32){
        let batch_size = batch.len() as f32; //used for the .step

        for &(inputs, targets) in batch{

            let mut activations = Vec::with_capacity(self.layers.len() + 1);
            activations.push(inputs.to_vec());

            for layer in &self.layers{
                let next = layer.forward(&activations.last().unwrap());
                activations.push(next);
            }

            let pred = activations.last().unwrap();
            let mut d_out = Vec::with_capacity(pred.len());
            for i in 0..pred.len(){
                d_out.push(dcost(pred[i], targets[i]));
            }

            for l in (0..self.layers.len()).rev(){
                d_out = self.layers[l].backward(&activations[l], &activations[l+1], &d_out,);

            }
        }

        self.t += 1;
        for layer in &mut self.layers{
            layer.step_adam(rate, batch_size, self.t);
        }
    }
}

