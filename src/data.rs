pub struct Data{
    pub input: Vec<f32>,
    pub target: Vec<f32>,
}

impl Data{
    pub fn new(input: &[f32], target: &[f32]) -> Self{
        Self{
            input: input.to_vec(),
            target: target.to_vec(),
        }
    }
}

pub struct XorRandomizer{
     state: u64,
}

impl XorRandomizer{
    pub fn new(seed: u64) -> Self{
        let state = if seed == 0 {69} else {seed};
        Self {state}
    }

    pub fn next_rng(&mut self) -> u64{
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

     pub fn shuffle<T>(&mut self, slice: &mut [T]){
        for i in (1..slice.len()).rev(){
            let j = (self.next_rng() as usize) % (i+1);
            slice.swap(i, j);
        }
    }
}

pub struct DataMiniBatches<'data>{
    data: &'data [Data],
    index: Vec<usize>,
    batch_size: usize,
    rng: XorRandomizer,
}

impl<'data> DataMiniBatches<'data>{
    pub fn new(data: &'data [Data], batch_size: usize, seed: u64) -> Self{
        assert!(!data.is_empty(), "dataset cannot be empty");
        assert!(batch_size > 0, "batch_size must be > 0");

        Self{
            data,
            index: (0..data.len()).collect(),
            batch_size,
            rng: XorRandomizer::new(seed),
        }
    }

    pub fn iter_epoch(&mut self) -> impl Iterator<Item = Vec<& 'data Data>> + '_{
        self.rng.shuffle(&mut self.index);
        let data = self.data;
        self.index.chunks(self.batch_size).map(move |chunk| chunk.iter().map(|&idx| &data[idx]).collect())
    }
}
 
