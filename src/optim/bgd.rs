use crate::modules::sequential::Sequential;
use crate::modules::AnyModule;
use crate::optim::grad::Grad;
use crate::optim::Optimizer;

pub struct BGD{
    lr: f32,
}

impl BGD{
    pub fn new(lr: f32) -> Self{
        assert!(lr.is_finite() && lr>=0.0, "Invalid Learning Rate for BGD");
        Self{lr}
    }

    pub fn step(&self, model: &mut Sequential, grad: &Grad){
        for (module, grad_opt) in model.modules.iter_mut().zip(&grad.modules){
            match (module, grad_opt){
                (AnyModule::Linear(linear), Some(g)) =>{
                    Self::update(&mut linear.weights, &g.weights, self.lr);
                    Self::update(&mut linear.bias, &g.bias, self.lr);
                }

                _ => {}
            }
        }
    }

    pub fn update(param: &mut [f32], grad: &[f32], lr: f32){
        assert_eq!(param.len(), grad.len(), "different len of parameter and grad");

        for (parameter, &g) in param.iter_mut().zip(grad.iter()){
            *parameter -= lr * g;
        }
    }
}

impl Optimizer for BGD{
    fn lr(&self) -> f32{
       self.lr 
    }
    fn set_lr(&mut self, lr: f32){
        self.lr = lr
    }
    fn step(&mut self, model: &mut Sequential, grad: &Grad){
        BGD::step(self, model, grad)
    }
}
