import math
from collections import defaultdict
import torch
from torch.optim.optimizer import Optimizer


class Adam(Optimizer):
    r"""Implements Adam algorithm.

    It has been proposed in `Adam: A Method for Stochastic Optimization`_.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        amsgrad (boolean, optional): whether to use the AMSGrad variant of this
            algorithm from the paper `On the Convergence of Adam and Beyond`_
            (default: False)

    .. _Adam\: A Method for Stochastic Optimization:
        https://arxiv.org/abs/1412.6980
    .. _On the Convergence of Adam and Beyond:
        https://openreview.net/forum?id=ryQu7f-RZ
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, svd=False, thres=1.001,
                 weight_decay=0, amsgrad=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(
                "Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(
                "Invalid beta parameter at index 1: {}".format(betas[1]))
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad, svd=svd,
                        thres=thres)
        super(Adam, self).__init__(params, defaults)

        self.eigens = defaultdict(dict)
        self.transforms = defaultdict(dict)

    def __setstate__(self, state):
        super(Adam, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
            group.setdefault('svd', False)

    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            svd = group['svd']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError(
                        'Adam does not support sparse gradients, please consider SparseAdam instead')

                update = self.get_update(group, grad, p)
                p.data.add_(update)
        return loss

    def get_transforms(self):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue
            for p in group['params']:
                # Removed: if p.grad is None: continue
                # This check caused SVD projection to be skipped in PyTorch 2.x
                if p not in self.eigens or len(self.eigens[p]) == 0:
                    continue
                thres = group['thres']
                eigen_values = self.eigens[p]['eigen_value']
                n_basis = eigen_values.shape[0]
                
                # Use energy-based selection: select null space basis (small eigenvalues)
                # thres represents the max energy ratio of selected basis (null space)
                # E.g., thres=0.001 means select basis whose cumulative energy <= 0.1% of total
                # These are the "unimportant" directions where gradient updates are allowed
                if thres < 1.0:
                    # Energy ratio mode: select null space (small eigenvalue basis)
                    # Sort indices by eigenvalue (ascending) - smallest first
                    sorted_idx = torch.argsort(eigen_values)  # ascending order
                    sorted_eigen = eigen_values[sorted_idx]
                    cumsum = torch.cumsum(sorted_eigen, dim=0)
                    total_energy = eigen_values.sum()
                    energy_ratio = cumsum / total_energy
                    # Select basis vectors up to thres energy (null space)
                    null_space_mask = energy_ratio <= thres
                    # Convert back to original index order
                    ind = torch.zeros(n_basis, dtype=torch.bool, device=eigen_values.device)
                    ind[sorted_idx[null_space_mask]] = True
                else:
                    # Original mode: thres >= 1 means condition number threshold
                    ind = eigen_values <= eigen_values[-1] * thres
                
                print('reserving basis {}/{}; cond: {}, radio:{}'.format(
                    ind.sum(), n_basis,
                    eigen_values[0] / eigen_values[-1],
                    eigen_values[ind].sum() / eigen_values.sum()
                ))
                # GVV^T
                # get the columns
                basis = self.eigens[p]['eigen_vector'][:, ind]
                transform = torch.mm(basis, basis.transpose(1, 0))
                self.transforms[p] = transform
                self.transforms[p].detach_()

    def get_eigens(self, fea_in):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue
            for p in group['params']:
                # Removed: if p.grad is None: continue
                # This check caused SVD projection to be skipped in PyTorch 2.x
                if p not in fea_in:
                    continue
                eigen = self.eigens[p]
                _, eigen_value, eigen_vector = torch.svd(fea_in[p], some=False)
                eigen['eigen_value'] = eigen_value
                eigen['eigen_vector'] = eigen_vector

    def get_update(self, group, grad, p):
        amsgrad = group['amsgrad']
        state = self.state[p]

        # State initialization
        if len(state) == 0:
            state['step'] = 0
            # Exponential moving average of gradient values
            state['exp_avg'] = torch.zeros_like(p.data)
            # Exponential moving average of squared gradient values
            state['exp_avg_sq'] = torch.zeros_like(p.data)
            if amsgrad:
                # Maintains max of all exp. moving avg. of sq. grad. values
                state['max_exp_avg_sq'] = torch.zeros_like(p.data)

        exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
        if amsgrad:
            max_exp_avg_sq = state['max_exp_avg_sq']
        beta1, beta2 = group['betas']

        state['step'] += 1

        if group['weight_decay'] != 0:
            grad = grad.add(p.data, alpha=group['weight_decay'])
        
        svd = group['svd']
        if svd and p in self.transforms:
             transform = self.transforms[p]
             # Move transform to same device as grad (CPU covariance -> GPU gradient)
             if transform.device != grad.device:
                 transform = transform.to(grad.device)
                 self.transforms[p] = transform  # Cache on correct device
             if len(grad.shape) == 4:
                 grad = torch.mm(grad.view(grad.size(0), -1), transform).view_as(grad)
             else:
                 grad = torch.mm(grad, transform)

        # Decay the first and second moment running average coefficient
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        if amsgrad:
            # Maintains the maximum of all 2nd moment running avg. till now
            torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
            # Use the max. for normalizing running avg. of gradient
            denom = max_exp_avg_sq.sqrt().add_(group['eps'])
        else:
            denom = exp_avg_sq.sqrt().add_(group['eps'])

        bias_correction1 = 1 - beta1 ** state['step']
        bias_correction2 = 1 - beta2 ** state['step']
        step_size = group['lr'] * \
            math.sqrt(bias_correction2) / bias_correction1
        update = - step_size * exp_avg / denom
        return update
