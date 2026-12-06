
// activation functions - based on f32

pub fn sigmoid(x: f32) -> f32{
    1.0 / (1.0 + (-x).exp())
}

pub fn dsigmoid(y: f32) -> f32{
    y * (1.0 - y)
}

pub fn relu(x: f32) -> f32{
    if x > 0.0 {x} else {0.0}
}

pub fn drelu(y: f32) -> f32{
    if y > 0.0 {1.0} else {0.0}
}

pub fn dcost(y: f32, t: f32) ->f32{
    2.0 * (y - t)
}
