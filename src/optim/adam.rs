use crate::modules::{AnyModule, Sequential};
use crate::optim::{Grad, Optimizer};

pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub t: usize,
    pub m_weights: Vec<Option<Vec<f32>>>,
    pub v_weights: Vec<Option<Vec<f32>>>,
    pub m_bias: Vec<Option<Vec<f32>>>,
    pub v_bias: Vec<Option<Vec<f32>>>,
}
#[derive(Clone, Copy)]
pub struct StepParam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub inv_bc1: f32,
    pub inv_bc2: f32,
    pub one_minus_beta1: f32,
    pub one_minus_beta2: f32,
}

impl Adam {
    pub fn new(model: &Sequential, lr: f32) -> Self {
        assert!(lr.is_finite() && lr >= 0.0, "Invalid lr for Adam optimizer");
        let len = model.modules.len();
        let mut m_weights = Vec::with_capacity(len);
        let mut v_weights = Vec::with_capacity(len);
        let mut m_bias = Vec::with_capacity(len);
        let mut v_bias = Vec::with_capacity(len);

        for module in &model.modules {
            match module {
                AnyModule::Linear(linear) => {
                    m_weights.push(Some(vec![0.0; linear.in_size * linear.out_size]));
                    v_weights.push(Some(vec![0.0; linear.in_size * linear.out_size]));
                    m_bias.push(Some(vec![0.0; linear.out_size]));
                    v_bias.push(Some(vec![0.0; linear.out_size]));
                }
                AnyModule::Activation(_) => {
                    m_weights.push(None);
                    v_weights.push(None);
                    m_bias.push(None);
                    v_bias.push(None);
                }
            }
        }

        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
            m_weights,
            v_weights,
            m_bias,
            v_bias,
        }
    }

    pub fn step(&mut self, model: &mut Sequential, grad: &Grad) {
        assert_eq!(
            model.modules.len(),
            grad.modules.len(),
            "(Adam)Sequential and Grad len mismatch"
        );
        assert_eq!(
            model.modules.len(),
            self.m_weights.len(),
            "(Adam)Optimizer state does not match model"
        );

        self.t += 1;

        let p = StepParam {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            inv_bc1: 1.0 / (1.0 - self.beta1.powi(self.t as i32)),
            inv_bc2: 1.0 / (1.0 - self.beta2.powi(self.t as i32)),
            one_minus_beta1: 1.0 - self.beta1,
            one_minus_beta2: 1.0 - self.beta2,
        };

        for i in 0..model.modules.len() {
            let (
                AnyModule::Linear(linear),
                Some(linear_grad),
                Some(mw),
                Some(vw),
                Some(mb),
                Some(vb),
            ) = (
                &mut model.modules[i],
                &grad.modules[i],
                &mut self.m_weights[i],
                &mut self.v_weights[i],
                &mut self.m_bias[i],
                &mut self.v_bias[i],
            )
            else {
                continue;
            };

            Self::update_slice(&mut linear.weights, &linear_grad.weights, mw, vw, p);
            Self::update_slice(&mut linear.bias, &linear_grad.bias, mb, vb, p);
        }
    }

    pub fn update_slice(
        param: &mut [f32],
        grad: &[f32],
        m_slice: &mut [f32],
        v_slice: &mut [f32],
        p: StepParam,
    ) {
        assert_eq!(
            param.len(),
            grad.len(),
            "(Adam): param and grad len are different"
        );
        assert_eq!(
            param.len(),
            m_slice.len(),
            "(Adam): param and m len are different"
        );
        assert_eq!(
            param.len(),
            v_slice.len(),
            "(Adam): param and v len ar different"
        );

        for (((w, &g), m), v) in param
            .iter_mut()
            .zip(grad.iter())
            .zip(m_slice.iter_mut())
            .zip(v_slice.iter_mut())
        {
            *m = p.beta1 * *m + p.one_minus_beta1 * g;
            *v = p.beta2 * *v + p.one_minus_beta2 * (g * g);

            let m_norm = *m * p.inv_bc1;
            let v_norm = *v * p.inv_bc2;

            *w -= p.lr * m_norm / (v_norm.sqrt() + p.eps);
        }
    }
}

impl Optimizer for Adam {
    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn step(&mut self, model: &mut Sequential, grad: &Grad) {
        Adam::step(self, model, grad);
    }
}
