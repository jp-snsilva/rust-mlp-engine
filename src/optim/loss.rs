use crate::math::activ_funct::dcost;

pub trait Loss{
    fn forward_backward(&self, prediction: &[f32], target: &[f32]) ->  (f32, Vec<f32>);
}

pub struct MSE;

impl Loss for MSE{
    fn forward_backward(&self, prediction: &[f32], target: &[f32]) -> (f32, Vec<f32>){
        assert_eq!(prediction.len(), target.len(), "prediction and target len mismatch");

        let mut sum = 0.0;
        let mut grads = Vec::with_capacity(prediction.len());
        for (&y, &t) in prediction.iter().zip(target.iter()){
            let diff = t - y;
            sum += diff * diff;
            grads.push(dcost(y, t)/(prediction.len() as f32));
        }

        (sum / (prediction.len() as f32), grads)
    }
}
