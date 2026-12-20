use crate::modules::{Activations, AnyModule, ForwardCache, Sequential};
use crate::optim::loss::Loss;
use crate::math::activ_funct::{drelu, dsigmoid};

#[derive(Clone)]
pub struct LinearGrad{
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct Grad{
    pub modules: Vec<Option<LinearGrad>>,
}

impl Grad{
    pub fn backward(
        model: &Sequential,
        cache: &ForwardCache,
        target: &[f32],
        loss: &dyn Loss,
    ) -> Grad {
        let pred = cache.output();
        let (_, delta) = loss.forward_backward(pred, target);
        Self::backward_with_delta(model, cache, delta)
    }

    pub fn backward_with_delta(
        model: &Sequential,
        cache: &ForwardCache,
        mut delta: Vec<f32>,
    ) -> Grad {
        assert_eq!(model.modules.len() + 1, cache.len(), "len of model sequential and cache mismatch");

        let mut grad = Grad{
            modules: vec![None; model.modules.len()],
        };

        for m in (0..model.modules.len()).rev(){
            match &model.modules[m]{
                AnyModule::Linear(linear) => {
                    let x = &cache.module_input(m);
                    let mut dw = vec![0.0f32; linear.out_size * linear.in_size];
                    let mut db = vec![0.0f32; linear.out_size];
                    let mut next_delta = if m > 0 {
                        vec![0.0f32; linear.in_size]
                    } else {
                        Vec::new()
                    };

                    for i in 0..linear.out_size{
                        let dz = delta[i];
                        db[i] = dz;

                        for j in 0..linear.in_size{
                            dw[(i * linear.in_size) + j] = dz * x[j];
                            if m > 0 {
                                next_delta[j] += dz * linear.weights[(i * linear.in_size) + j];
                            }
                        }
                    }

                    grad.modules[m] = Some(LinearGrad{
                        weights: dw,
                        bias: db,
                    });

                    if m > 0{
                        delta = next_delta;
                    }
                }

                AnyModule::Activation(activation) => {
                    let y = &cache.module_output(m);
                    match activation{
                        Activations::Relu => {
                            for (d, &out) in delta.iter_mut().zip(y.iter()){
                                *d *= drelu(out);
                            }
                        }

                        Activations::Sigmoid => {
                            for (d, &out) in delta.iter_mut().zip(y.iter()){
                                *d *= dsigmoid(out);
                            }
                        }
                    }
                }
            }
        }

        grad
    }

    pub fn zeros(model: &Sequential) -> Self{
        let modules = model
            .modules
            .iter()
            .map(|m| match m{
                AnyModule::Linear(linear) => Some(LinearGrad{
                    weights: vec![0.0; linear.in_size * linear.out_size],
                    bias: vec![0.0; linear.out_size],
                }),
                AnyModule::Activation(_) => None,
            })
            .collect();

        Self {modules}
    }

    pub fn add_assign(&mut self, other_grad: &Grad){
        for (dst, src) in self.modules.iter_mut().zip(&other_grad.modules){
            if let (Some(d), Some(s)) = (dst, src){
                for (dw, &sw) in d.weights.iter_mut().zip(&s.weights){
                    *dw += sw;
                }

                for (db, &sb) in d.bias.iter_mut().zip(&s.bias){
                    *db += sb;
                }
            }
        }
    }

    pub fn scale(&mut self, factor: f32){
        for g in self.modules.iter_mut().flatten(){
            for w in &mut g.weights{
                *w *= factor;
            }

            for b in &mut g.bias{
                *b *= factor;
            }
        }
    }
}

