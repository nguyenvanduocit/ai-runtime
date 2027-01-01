//! Without Metal there is no graph: a prompt takes the same path as every other row.
use super::{Block, Weights};
use std::{convert::Infallible, marker::PhantomData};

pub(super) struct Graph<'a>(Infallible, PhantomData<&'a ()>);

impl<'a> Graph<'a> {
    pub(super) fn new(_: &'a Weights) -> Option<Self> {
        None
    }
    pub(super) fn run(&mut self, _: &mut [f32], _: &mut [Block<'_>]) -> bool {
        match self.0 {}
    }
}
