import torch

class GradientReversalFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.strength * grad_output, None

def grad_reverse(x, strength=1.0):
    return GradientReversalFunction.apply(x, strength)