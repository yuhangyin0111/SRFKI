import os
import json
import math
import time
import torch
import pprint
import argparse
import numpy as np
import pandas as pd

from torch.autograd import Variable
from helpers.utils import float_type, to_data, \
    check_or_create_dir, zeros_like, expand_dims, \
    append_to_csv, ones, zeros, uniform, normal, eye

parser = argparse.ArgumentParser(description='SRF Pytorch')

# Task parameters
parser.add_argument('--linfty-ball', action='store_true', default=False,
                    help='project sqrt(gamm) on linfty_ball instead of gamma on simplex (default: False)')
parser.add_argument('--l2-ball', action='store_true', default=False,
                    help='project sqrt(gamm) on l2_ball instead of gamma on simplex (default: False)')
parser.add_argument('--simplex-novec', action='store_true', default=False,
                    help='run nonvectorised simplex-project instead of simplex-project-vectorised (default: False)')
parser.add_argument('--use-ista', action='store_true', default=False,
                    help='run gamma-ista instead of gamma-fista (default: False)')
parser.add_argument('--exp-name', type=str, default="",
                    help="add a custom experiment name (default: None)")
parser.add_argument('--input-dir', type=str, default="./Experiments/Data",
                    help="input directory (default: ./Experiments/Data)")
parser.add_argument('--output-dir', type=str, default="./Experiments/Results",
                    help="output result directory (default: ./Experiments/Data)")
parser.add_argument('--kernel-type', type=str, default="gauss",
                    help="""kernel type : [pol, polhom, gauss, lin] (default: gauss)""")
parser.add_argument('--kernel-param', type=float, default=1.0, help="param for kernel (default: 1.0)")
parser.add_argument('--lambda-min', type=float, default=-9.8, help="min range val for lambda search (default: -9.8)")
parser.add_argument('--lambda-max', type=float, default=0.0, help="max range val for lambda search (default: 0.0)")
parser.add_argument('--lambda-step', type=float, default=0.2, help="step value for lambda search (default: 0.2)")
parser.add_argument('--update-thresh', type=float, default=1e-5, help="update threshold (default: 1e-5)")
parser.add_argument('--num-avg-samples', type=float, default=5,
                    help="how many samples to avg over for exit condition (default: 5)")
parser.add_argument('--num-features', type=int, default=300, help="number of features to use (default: 300)")
parser.add_argument('--max-srf-algo-iter', type=int, default=1000, help="max iters for main srf algo (default: 1000)")
parser.add_argument('--max-gamma-solver-iter', type=int, default=100, help="max iters for gamma-solver (default: 100)")
parser.add_argument('--debug', action='store_true', default=False,
                    help='print debug information on sizing, etc (default: False)')

# Optional parameters mainly used for testing
parser.add_argument('--use-manual-grad', action='store_true', default=False,
                    help='uses manual gradFunc instead of autograd (default: False)')
parser.add_argument('--use-steepest-descent', action='store_true', default=False,
                    help='uses steepest descent instead of LU solver (default: False)')
parser.add_argument('--bootstrap-iterations', type=int, default=5,
                    help='number of bootstrap iterations to average gamma (default: 10)')
parser.add_argument('--q', type=float, default=0.2, help="FDR level for Knockoff (default: 0.2)")



# Device parameters
parser.add_argument('--seed', type=int, default=None,
                    help='seed for numpy and pytorch (default: None)')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disables CUDA training')
args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()


def compute_knockoff_statistics(z, z_tilde):
    """Compute knockoff statistics using absolute difference."""
    return np.abs(z) - np.abs(z_tilde)

def select_variables(W, q, use_plus=False):
    """Knockoff or Knockoff+ variable selection."""
    t = np.sort(np.concatenate(([0], np.abs(W))))
    ratio = []

    for tt in t:
        numerator = np.sum(W <= -tt)
        if use_plus:
            numerator += 1  # Knockoff+ adjustment
        denominator = max(1, np.sum(W >= tt))
        ratio.append(numerator / denominator)

    idx = np.where(np.array(ratio) <= q)[0]
    T = t[idx[0]] if len(idx) > 0 else np.inf
    selected = np.where(W >= T)[0]
    return selected

def load_data(args):
    '''
    读取训练数据和标签文件（trainX.csv 和 trainy.csv），随机打乱后按 6:2:2 的比例切分为
    训练集 (train)、验证集 (valid) 和测试集 (test)，并转换为 PyTorch tensors。
    支持在 GPU 上运行（如果可用）。

    参数：
        args: 包含配置参数的对象，需包含以下属性：
            - input_dir: 数据文件的目录路径
            - exp_name: 当前实验名称（用于构建完整路径）
            - cuda: 是否启用 GPU 加速（布尔值）

    返回值：
        一个字典，包含训练集、验证集和测试集的特征和标签，结构如下：
        {
            'train': {'x': train_x_tensor, 'y': train_y_tensor},
            'valid': {'x': valid_x_tensor, 'y': valid_y_tensor},
            'test':  {'x': test_x_tensor,  'y': test_y_tensor}
        }
    '''
    # 构建数据文件的完整路径
    base_path = os.path.join(args.input_dir, args.exp_name)

    # 读取特征数据 (trainX.csv) 和标签数据 (trainy.csv)
    # 使用 pandas 读取文件，并将其转换为 NumPy 数组，类型为 np.float32
    data_x = pd.read_csv(os.path.join(base_path, 'trainX.csv'), header=None).values.astype(np.float32)
    data_y = pd.read_csv(os.path.join(base_path, 'trainy.csv'), header=None).values.astype(np.float32)

    # 确保特征数据和标签数据的样本数量一致，否则抛出异常
    assert data_x.shape[0] == data_y.shape[0], "Mismatch between data and labels size."

    # 获取样本总数
    n_samples = data_x.shape[0]

    # 生成一个从 0 到 n_samples 的随机排列，用于打乱数据顺序
    indices = np.random.permutation(n_samples)

    # 根据随机排列重新组织数据
    data_x = data_x[indices]
    data_y = data_y[indices]

    # 根据 6:2:2 的比例计算每个数据集的分割索引
    train_end = int(0.6 * n_samples)  # 训练集的结束索引
    valid_end = int(0.8 * n_samples)  # 验证集的结束索引（测试集的起始索引）

    # 划分训练集
    train_x = data_x[:train_end]
    train_y = data_y[:train_end]

    # 划分验证集
    valid_x = data_x[train_end:valid_end]
    valid_y = data_y[train_end:valid_end]

    # 划分测试集
    test_x = data_x[valid_end:]
    test_y = data_y[valid_end:]

    # 将 NumPy 数组转换为 PyTorch 张量
    # 如果启用 GPU 加速 (args.cuda 为 True)，将数据传递到 GPU
    return {
        'train': {
            'x': torch.from_numpy(train_x).cuda() if args.cuda else torch.from_numpy(train_x),
            'y': torch.from_numpy(train_y).cuda() if args.cuda else torch.from_numpy(train_y)
        },
        'valid': {
            'x': torch.from_numpy(valid_x).cuda() if args.cuda else torch.from_numpy(valid_x),
            'y': torch.from_numpy(valid_y).cuda() if args.cuda else torch.from_numpy(valid_y)
        },
        'test': {
            'x': torch.from_numpy(test_x).cuda() if args.cuda else torch.from_numpy(test_x),
            'y': torch.from_numpy(test_y).cuda() if args.cuda else torch.from_numpy(test_y)
        }
    }


def l2_loss(preds, targets, reduce_mean=True):
    diff = preds - targets
    reduce_fn = torch.mean if reduce_mean else torch.sum
    return reduce_fn(diff*diff)

def solve_lin_eqn(A, b, cuda=False):
    '''
    使用 LU 分解求解线性方程组 Ax = b。

    参数：
        A: 系数矩阵 (torch.Tensor)
        b: 右侧常数向量 (torch.Tensor)
        cuda: 是否启用 GPU 加速（布尔值，默认为 False）

    返回值：
        w: 解向量 x (torch.Tensor)
    '''
    # 使用 PyTorch 的线性代数模块求解 Ax = b
    w = torch.linalg.solve(A, b)

    # 如果开启 debug 模式，则打印解的误差（L2 损失）
    if args.debug:
        print('\nlinear solver loss: {}'.format(l2_loss(A.mm(w), b)))

    return w


def steepest_descent(A, b, init_w, max_iter=1000, update_thresh=1e-5, cuda=False):
    '''
    使用最速下降法求解线性方程组 Ax = b（已废弃）。

    参数：
        A: 系数矩阵 (torch.Tensor)
        b: 右侧常数向量 (torch.Tensor)
        init_w: 初始解向量 (torch.Tensor)
        max_iter: 最大迭代次数（默认为 1000）
        update_thresh: 更新阈值，用于判断收敛（默认为 1e-5）
        cuda: 是否启用 GPU 加速（布尔值，默认为 False）

    返回值：
        w: 解向量 x (torch.Tensor)
    '''
    # 初始化解向量 w
    w = init_w

    # 计算初始残差向量 r = b - A * w
    res = (b - A.mm(w))

    # 最速下降法的迭代过程
    for i in range(max_iter):
        # 计算 A * r，用于加速计算
        Ar = A.mm(res)

        # 计算步长 α = (r^T * r) / (r^T * A * r)
        aStep = (torch.transpose(res, 1, 0).mm(res)) / (torch.transpose(res, 1, 0).mm(Ar))

        # 更新解向量 w = w + α * r
        w = w + aStep * res

        # 保存当前残差，并计算新的残差
        resOld = res
        res = resOld - aStep * Ar

        # 检查残差的更新幅度是否小于阈值
        if torch.norm(res - resOld) < update_thresh:
            break

    # 如果开启 debug 模式，则打印残差的范数
    if args.debug:
        print('\nlinear solver loss: {}'.format(torch.norm(res)))

    return w


def gamma_fista_loss(g_temp, X, B, y, a, epsilon, n):
    '''
    计算基于 FISTA (Fast Iterative Shrinkage-Thresholding Algorithm) 的损失函数。

    参数：
        g_temp: gamma 参数的临时值（对于 L2 和 L∞ 范数约束，这是 gamma 的平方根）
        X: 输入特征矩阵 (torch.Tensor)
        B: 偏置矩阵或向量 (torch.Tensor)
        y: 标签向量 (torch.Tensor)
        a: 系数向量 (torch.Tensor)
        epsilon: 权重变换矩阵 (torch.Tensor)
        n: 样本数量（用于归一化损失）

    返回值：
        归一化的 FISTA 损失值（标量）
    '''
    # 如果是 L2 球约束或 L∞ 球约束，计算 omg 为 epsilon 矩阵与 g_temp^2 的对角矩阵乘积
    if args.l2_ball or args.linfty_ball:
        # g_temp 的平方，并生成对角矩阵
        omg = epsilon.mm(torch.diag(torch.mul(g_temp, g_temp)))
    else:
        # 否则直接用 g_temp 生成对角矩阵
        omg = epsilon.mm(torch.diag(g_temp))

    # 计算中间变量 Z
    # Z = cos(X * omg^T + B)
    Z = torch.cos(X.mm(torch.transpose(omg, 1, 0)) + B)

    # 计算预测值与真实值的差异 (y - Z * a)
    diff = y - Z.mm(a)

    # 计算误差向量的 L2 范数
    norm_diff = torch.norm(diff.squeeze())

    # 返回归一化的损失值 (1/2n) * ||y - Z * a||^2
    return (0.5 / n) * (norm_diff * norm_diff)


def gamma_ista(X, y, init_g, a, epsilon, B, constrain_size):
    ''' for l2_ball and linfty_ball init_g and out_g are sqaure root of gamma '''
    n, d = list(X.size())
    obj_history = np.zeros(args.max_gamma_solver_iter, dtype=np.float32)

    # initiate grad descent motoring
    out_g = to_data(init_g.clone())
    obj_history[0] = gamma_fista_loss(out_g, X, B, y, a, epsilon, n)

    # initiate ISTA variables
    alpha, beta = 100, 0.5

    # do the ISTA projected grad descent
    for i in range(1, args.max_gamma_solver_iter):
        epsilon, B, X, y, a, out_g = [Variable(to_data(epsilon)), Variable(to_data(B)), Variable(to_data(X)),
                                      Variable(to_data(y)), Variable(to_data(a)),
                                      Variable(to_data(out_g), requires_grad=True)]

        # compute gradient of gY w.r.t. gamma fista loss
        if not args.use_manual_grad: # default uses autograd
            grad_g = torch.autograd.grad(gamma_fista_loss(out_g, X, B, y, a, epsilon, n), out_g)[0]
        else:
            grad_g = grad_func(out_g, d, n, B, y, epsilon, X, a)

        while alpha > args.update_thresh:
            grad_update = out_g - alpha * grad_g
            if args.l2_ball:
                gNew = grad_update if torch.norm(grad_update.data) <= constrain_size else constrain_size * grad_update / torch.norm(grad_update)
            elif args.linfty_ball:
                in_ball = torch.le(torch.abs(grad_update), constrain_size).float()
                gNew = torch.mul(in_ball, grad_update)
                gNew = torch.add(gNew, -constrain_size, torch.lt(grad_update, -constrain_size).float())
                gNew = torch.add(gNew, constrain_size, torch.gt(grad_update, constrain_size).float())
            elif args.simplex_novec:
                gNew = simplex_project(torch.unsqueeze(grad_update,1), args=args, simplex_size=constrain_size)
            else:
                gNew = simplex_project_vectorised(torch.unsqueeze(grad_update,1), args=args, simplex_size=constrain_size)
            gDiff = gNew - out_g
            objNew = gamma_fista_loss(gNew, X, B, y, a, epsilon, n)
            objY = gamma_fista_loss(out_g, X, B, y, a, epsilon, n)
            qual = objY + grad_g.dot(gDiff) + 0.5 / alpha * (gDiff.dot(gDiff))

            if objNew.data[0] <= qual.data[0]:
                changedG = 1                                  # updated g
                break
            else:
                changedG = 0                                  # g same as before
                alpha = alpha*beta

        if changedG:
            out_g = gNew
            loss = gamma_fista_loss(out_g, X, B, y, a, epsilon, n)
            obj_history[i] = loss.detach().data[0]
        else:
            obj_history[i] = obj_history[i - 1]

        if i > args.num_avg_samples \
           and sum(obj_history[i - (args.num_avg_samples - 1):i] - obj_history[i]) < args.update_thresh:
            if obj_history[i] - obj_history[0] > args.update_thresh:
                print(obj_history)
                raise Exception('gammaISTA: something fishy obj_history[{}]={} > obj_history[0]={}'.format(
                    i, obj_history[i], obj_history[0]
                ))
            break

    return out_g

def grad_func(gTemp, d, n, B, y, epsilon, X, a):
    ''' just to test if autograd is the problem.
        result: it is not.'''
    gradValue = zeros([d, 1], cuda=args.cuda)
    xgeb = X.mm(torch.diag(gTemp)).mm(torch.transpose(epsilon, 1, 0)) + B
    omgCos = torch.cos(xgeb)
    omgSin = torch.sin(xgeb)
    yZa = torch.transpose(y - omgCos.mm(a), 1, 0)
    for dIdx in range(d):
        xE = expand_dims(X[:, dIdx].contiguous(), 1).mm(
            torch.transpose(expand_dims(epsilon[:, dIdx].contiguous(), 1), 1, 0)
        )
        dZ = omgSin * xE
        gradValue[dIdx] = to_data(yZa.mm(dZ).mm(a) / n)

    return Variable(gradValue.squeeze())


def gamma_fista(X, y, init_g, a, epsilon, B, constrain_size):
    ''' for l2_ball init_g and out_g are sqaure root of gamma '''
    n, d = list(X.size())
    obj_history = np.zeros(args.max_gamma_solver_iter, dtype=np.float32)

    # initiate grad descent motoring
    out_g = to_data(init_g.clone())
    obj_history[0] = gamma_fista_loss(out_g, X, B, y, a, epsilon, n)

    # initiate FISTA variables
    titer, gY, alpha, beta = 1.0, out_g.clone(), 100, 0.5

    # do the accelerated projected grad descent
    for i in range(1, args.max_gamma_solver_iter):
        # wrap our computation graph in Variables to use autograd
        epsilon, gY, B, X, y, a, out_g = [Variable(to_data(epsilon)), Variable(to_data(gY), requires_grad=True),
                                          Variable(to_data(B)), Variable(to_data(X)), Variable(to_data(y)),
                                          Variable(to_data(a)), Variable(to_data(out_g))]

        # compute gradient of gY w.r.t. gamma fista loss
        if not args.use_manual_grad: # default uses autograd
            grad_g = torch.autograd.grad(gamma_fista_loss(gY, X, B, y, a, epsilon, n), gY)[0]
        else:
            grad_g = grad_func(gY, d, n, B, y, epsilon, X, a)

        # sanity check on gradient sizing
        assert grad_g.size() == gY.size(), "grads [{}] do not match tensor [{}]".format(
            grad_g.size(), gY.size()
        )
        if args.debug:
            print("\n\t gY = ", gY.size(),
                  "\n\t d(gY) = ", grad_g.size(),
                  "\n\t norm(d(gY)) = ", torch.norm(grad_g).data[0])

        # main solver loop
        while alpha > args.update_thresh:
            grad_update = gY - alpha * grad_g
            if args.l2_ball:
                gNew = grad_update if torch.norm(grad_update.data) <= constrain_size else constrain_size * grad_update / torch.norm(grad_update)
            elif args.linfty_ball:
                in_ball = torch.le(torch.abs(grad_update), constrain_size).float()
                gNew = torch.mul(in_ball, grad_update)
                gNew = torch.add(gNew, -constrain_size, torch.lt(grad_update, -constrain_size).float())
                gNew = torch.add(gNew, constrain_size, torch.gt(grad_update, constrain_size).float())
            elif args.simplex_novec:
                gNew = simplex_project(torch.unsqueeze(grad_update,1), args=args, simplex_size=constrain_size)
            else:
                gNew = simplex_project_vectorised(torch.unsqueeze(grad_update,1), args=args, simplex_size=constrain_size)
            gDiff = gNew - gY
            objNew = gamma_fista_loss(gNew, X, B, y, a, epsilon, n)
            objY = gamma_fista_loss(gY, X, B, y, a, epsilon, n)
            qual = objY + grad_g.dot(gDiff) + (0.5 / alpha * (gDiff.dot(gDiff)))

            if args.debug:
                print("\n\t gNew = ", gNew.size(),
                      "\n\t gDiff = ", gDiff.size(),
                      "\n\t objNew = ", objNew.size(),
                      "\n\t objY = ", objY.size(),
                      "\n\t qualifier = ", qual.size())

            if objNew.item() <= qual.item():
                tNew = 0.5 + math.sqrt(1 + 4.0 * titer * titer)/2  # eq 4.2
                gY = gNew + ((titer-1) / tNew * (gNew - out_g))    # eq. 4.3
                titer, out_g = tNew, gNew.clone()                  #  and update titer and gamma
                changedG = 1                                       # updated g
                break
            else:
                changedG = 0                                       # g same as before
                alpha = alpha*beta

        if changedG:
            loss = gamma_fista_loss(out_g, X, B, y, a, epsilon, n)
            obj_history[i] = loss.detach().item()
        else:
            obj_history[i] = obj_history[i - 1]

        if i > args.num_avg_samples \
           and sum(obj_history[i - (args.num_avg_samples - 1):i] - obj_history[i]) < args.update_thresh:
            # sanity check if there is no update throughout
            if obj_history[i] - obj_history[0] > args.update_thresh:
                print(obj_history)
                print('gammaFISTA: something fishy obj_history[{}]={} > obj_history[0]={}'.format(
                    i, obj_history[i], obj_history[0]
                ))

            break

    return out_g

def loss_function(a, y, Z, lbda, n):
    # n = Z.size(0) ?
    norm_a = torch.norm(a.squeeze())
    diff = y - Z.mm(a)
    norm_diff = torch.norm(diff.squeeze())
    return (0.5 / n)*(norm_diff * norm_diff) + (0.5 * lbda * norm_a * norm_a)


def srf_algo(X, y, lbda, args):
    n, d = list(X.size()) # bad variable naming, what is n, d?
    epsilon = normal([args.num_features, X.size(1)], cuda=args.cuda)
    b = 2 * np.pi * uniform([args.num_features, 1], cuda=args.cuda)
    B = ones([n, 1], cuda=args.cuda).mm(torch.transpose(b, 1, 0))
    gamma = Variable(1 / args.kernel_param * ones([d], cuda=args.cuda))
    omg = epsilon.mm(torch.diag(gamma.data))
    if args.l2_ball:
        gamma_sqrt = torch.sqrt(gamma)
        constrain_size = torch.norm(gamma_sqrt.data)
    elif args.linfty_ball:
        gamma_sqrt = torch.sqrt(gamma)
        constrain_size = torch.max(torch.abs(gamma_sqrt.data))
    else:
        constrain_size = torch.sum(gamma.data)

    if args.debug:
        print("[n, d] = ", [n, d])
        print("sizing: \n\t epsilon = ", epsilon.size(), "\n\t b = ", b.size(),
              "\n\t B = ", B.size(), "\n\t gamma = ",
              gamma.size(), "\n\t omg = ", omg.size())

    # rand features
    Z = torch.cos(X.mm(torch.transpose(omg, 1, 0)) + B)

    # init model params
    num_feat_eye = eye(args.num_features, args.cuda)
    if not args.use_steepest_descent:
        a = solve_lin_eqn(A=(torch.transpose(Z, 1, 0).mm(Z) + n * lbda * num_feat_eye),
                          b=(torch.transpose(Z, 1, 0).mm(y)), cuda=args.cuda)
    else:
        a = steepest_descent(A=(torch.transpose(Z, 1, 0).mm(Z) + n * lbda * num_feat_eye),
                             b=(torch.transpose(Z, 1, 0).mm(y)),
                             init_w=(normal([args.num_features, 1], cuda=args.cuda)),
                             cuda=args.cuda)

    # keep track of objective function
    obj_history = np.zeros(args.max_srf_algo_iter, dtype=np.float32)
    obj_history[0] = loss_function(a, y, Z, lbda, n)

    # main loop
    for i in range(1, args.max_srf_algo_iter):
        # step 1: new rescaling gamma with fixed params a
        if (args.l2_ball or args.linfty_ball) and not args.use_ista: # default uses fista
            gamma_sqrt = gamma_fista(X, y, gamma_sqrt, a, epsilon, B, constrain_size)
            gamma = torch.mul(gamma_sqrt,gamma_sqrt)
        elif (args.l2_ball or args.linfty_ball):
            gamma_sqrt = gamma_ista(X, y, gamma_sqrt, a, epsilon, B, constrain_size)
            gamma = torch.mul(gamma_sqrt,gamma_sqrt)
        elif not args.use_ista: # default uses fista
            gamma = gamma_fista(X, y, gamma, a, epsilon, B, constrain_size)
        else:
            gamma = gamma_ista(X, y, gamma, a, epsilon, B, constrain_size)

        # step2: ridge over rand features with fixed scaling gamma
        omg = to_data(epsilon).mm(torch.diag(to_data(gamma)))
        Z = torch.cos(to_data(X).mm(torch.transpose(omg, 1, 0)) +
                      ones([n, 1], cuda=args.cuda).mm(torch.transpose(to_data(b), 1, 0)))

        # solve for a using a linear solver
        if not args.use_steepest_descent: # default uses LU
            a = solve_lin_eqn(A=(torch.transpose(Z, 1, 0).mm(Z) + n * lbda * num_feat_eye),
                              b=(torch.transpose(Z, 1, 0).mm(y)), cuda=args.cuda)
        else:
            a = steepest_descent(A=(torch.transpose(Z, 1, 0).mm(Z) + n * lbda * num_feat_eye),
                                 b=(torch.transpose(Z, 1, 0).mm(y)), init_w=a, cuda=args.cuda)

        # keep track of the objective history
        obj_history[i] = loss_function(a, y, Z, lbda, n)
        if obj_history[i] > obj_history[i - 1]:
            print('SRF: something fishy obj_history[{}]={} > obj_history[{}]={}\n'.format(
                i, obj_history[i], i-1, obj_history[i]
            ))

        # check convergence using sum of last 'num_avg_samples'
        if i > args.num_avg_samples \
           and sum(obj_history[i - (args.num_avg_samples - 1):i] - obj_history[i]) < args.update_thresh:
            print("update thresh [{}] satisfied at interval {}, exiting...".format(args.update_thresh, i))
            break

    if args.debug:
        print('gamma = ', gamma)

    # return a map of outputs
    return {
        'obj_history': obj_history,
        'omg': omg,
        'b': b,
        'a': a,
        'gamma': gamma
    }


def predict_linear(X, y, w, reduce_dim=0):
    ''' simply linearly projects and returns mse '''
    # print("z = ", X.size(), " | y = ", y.size(), " w = ", w.size())
    if w.dim() < 2:
        w = expand_dims(w.contiguous(), 1)

    preds = X.mm(w)
    errs = torch.mean((preds - y)**2, reduce_dim)
    return preds, errs


def simplex_project(in_vec, args, simplex_size=1):
    '''
    original func for simplex project as used in SRFF
    Chen, Yunmei, and Xiaojing Ye. Projection onto a simplex. arXiv preprint arXiv:1101.6081 (2011).
    '''
    num_el = len(in_vec)
    if args.debug:
        print("\n\t num_el = ", num_el,
              "\n\t constrain_size = ", simplex_size)

    bget = False
    sorted_vec, _ = torch.sort(in_vec, descending=True)
    tmp_sum, tmax = 0., -np.inf

    for ii in range(1, num_el): # inner loop
        tmp_sum = tmp_sum + sorted_vec[ii - 1]
        tmax = (tmp_sum - simplex_size) / ii
        if tmax.data[0] >= sorted_vec[ii].data[0]:
            bget = True
            break

    if not bget:
        tmax = (tmp_sum + sorted_vec[num_el - 1] - simplex_size) / num_el

    # get the element-wise max against a 0 vector
    elementwise_max = torch.max(in_vec - tmax, zeros_like(in_vec))
    out_vec = elementwise_max

    return torch.squeeze(out_vec)


def simplex_project_vectorised(in_vec, args, simplex_size=1):
    '''
    vectorised version of simplex project with Moreau
    Chen, Yunmei, and Xiaojing Ye. Projection onto a simplex. arXiv preprint arXiv:1101.6081 (2011).
    '''
    num_el = len(in_vec)
    if args.debug:
        print("\n\t num_el = ", num_el,
              "\n\t constrain_size = ", simplex_size)

    sorted_vec, _ = torch.sort(in_vec, descending=True)
    list_idx = torch.arange(1, num_el)
    list_idx = list_idx.cuda() if args.cuda else list_idx
    tmpsum = torch.cumsum(sorted_vec, dim=0)
    tmpmax = (torch.squeeze(tmpsum.data[0:num_el-1]) - simplex_size) / list_idx
    tcheck = torch.ge(tmpmax,  torch.squeeze(sorted_vec.data[1:num_el]))

    if torch.sum(tcheck) > 0:
        tmax_ind = torch.min(torch.masked_select(list_idx, tcheck)) - 1
        tmax = tmpmax[int(tmax_ind)]
    else:
        tmax = (tmpsum[num_el-1] - simplex_size) / num_el

    out_vec = torch.max(in_vec - tmax, zeros_like(in_vec))

    return torch.squeeze(out_vec)

def find_min_valid_err(valid_results_maps):
    ''' takes a list of tensors, concats then on batch and finds min '''
    if isinstance(valid_results_maps, (list, tuple)):
        valid_errors = np.vstack([vm['errors'] for vm in valid_results_maps]).reshape(-1)
    else:
        valid_errors = valid_results_maps['errors']

    min_idx = np.argmin(valid_errors)
    min_val = valid_errors[min_idx]
    return min_val, min_idx


def normest(mat):
    # XXX: version of pytorch on baobab doesnt have magma GPU support
    # if you install it normally it should have GPU SVD
    # _, S, _ = mat.cpu().svd()
    _, S, _ = mat.svd()
    return torch.max(S)


def srf_run(args):
    total_start_time = time.time()
    aggregated_gammas = []
    aggregated_test_errors = []

    for boot_iter in range(args.bootstrap_iterations):
        print(f"\nBootstrap iteration {boot_iter+1}/{args.bootstrap_iterations}")

        loader = load_data(args)
        sigma = normest(torch.transpose(loader['train']['x'], 1, 0).mm(loader['train']['x']))
        range_lambdas = torch.arange(start=args.lambda_min, end=args.lambda_max, step=args.lambda_step)
        if args.cuda:
            range_lambdas = range_lambdas.cuda()
        lambdas = sigma * torch.pow(10, range_lambdas)

        train_results_map, valid_results_map = [{} for _ in range(len(lambdas))], [{} for _ in range(len(lambdas))]

        for i, lambda_val in enumerate(lambdas):
            print(f"srf : trainining {i}: with lambda {lambda_val.item()}")
            train_results_map[i] = srf_algo(loader['train']['x'], loader['train']['y'], lambda_val, args)

            ones_mat = ones([loader['valid']['x'].size(0), 1], cuda=args.cuda)
            Z_valid = torch.cos(loader['valid']['x'].mm(torch.transpose(train_results_map[i]['omg'], 1, 0))
                                + ones_mat.mm(torch.transpose(train_results_map[i]['b'], 1, 0)))
            _, valid_error = predict_linear(Z_valid, loader['valid']['y'], train_results_map[i]['a'])
            valid_results_map[i]['errors'] = np.asarray([valid_error])

        min_val_err, min_val_idx = find_min_valid_err(valid_results_map)
        best_model = train_results_map[min_val_idx]

        ones_mat = ones([loader['test']['x'].size(0), 1], cuda=args.cuda)
        ZTest = torch.cos(loader['test']['x'].mm(torch.transpose(best_model['omg'], 1, 0))
                          + ones_mat.mm(torch.transpose(best_model['b'], 1, 0)))
        test_preds, test_err = predict_linear(ZTest, loader['test']['y'], best_model['a'])

        aggregated_gammas.append(to_data(best_model['gamma']).cpu().numpy())
        aggregated_test_errors.append(test_err.item())

        print(f"Bootstrap {boot_iter+1}: Test error = {test_err.item()}")

        # Save current bootstrap results
        test_results_map = {
            'preds': test_preds,
            'error': np.array([test_err.item()]),
            'gamma': best_model['gamma']
        }
        save_results(train_results_map, valid_results_map, test_results_map, lambdas)

    # Average over bootstraps
    avg_gamma = np.mean(aggregated_gammas, axis=0)
    avg_test_error = np.mean(aggregated_test_errors)

    print(f"\nAverage Test Error across {args.bootstrap_iterations} bootstrap iterations: {avg_test_error}")
    print(f"Average Gamma:\n{avg_gamma}")

    total_end_time = time.time()
    print("Total SRF algorithm runtime: {:.3f} ms".format((total_end_time - total_start_time) * 1000.0))

    # Save final results
    output_dir = os.path.join(args.output_dir, args.exp_name)
    check_or_create_dir(output_dir)
    np.save(os.path.join(output_dir, 'avg_gamma.npy'), avg_gamma)
    np.save(os.path.join(output_dir, 'avg_test_error.npy'), avg_test_error)

    # Save CSVs
    pd.DataFrame(avg_gamma).to_csv(
        os.path.join(output_dir, 'avg_gamma.csv'),
        index=False,
        header=False,
        mode='a'
    )
    pd.DataFrame([avg_test_error]).to_csv(
        os.path.join(output_dir, 'avg_error.csv'),
        index=False,
        header=False,
        mode='a'
    )

    # Knockoff analysis
    try:
        gamma_len = len(avg_gamma)
        if gamma_len % 2 != 0:
            raise ValueError("Length of avg_gamma must be even for Knockoff test (z + z_tilde)")

        p = gamma_len // 2
        z = avg_gamma[:p]
        z_tilde = avg_gamma[p:]
        W = compute_knockoff_statistics(z, z_tilde)

        selected_standard = select_variables(W, q=0.2, use_plus=False)
        selected_plus = select_variables(W, q=0.2, use_plus=True)

        print("\n======= Knockoff Analysis Result =======")
        print(f"Computed W:\n{W}")

        if selected_standard.size > 0:
            print(f"\nKnockoff selected indices (standard): {selected_standard.tolist()}")
        else:
            print("\n⚠️ Knockoff (standard): No variables selected.")

        if selected_plus.size > 0:
            print(f"Knockoff+ selected indices: {selected_plus.tolist()}")
        else:
            print("⚠️ Knockoff+ : No variables selected.")
        print("========================================\n")

        # Save results
        pd.DataFrame(W).to_csv(os.path.join(output_dir, 'knockoff_W.csv'), index=False, header=False)
        pd.DataFrame(selected_standard).to_csv(os.path.join(output_dir, 'knockoff_selected.csv'), index=False, header=False)
        pd.DataFrame(selected_plus).to_csv(os.path.join(output_dir, 'knockoff_plus_selected.csv'), index=False, header=False)

    except Exception as e:
        print(f"[Knockoff error] {str(e)}")


def save_results(train_results_map, valid_results_map, test_results_map, lambdas):
    ''' helper to take maps and save them to output csvs '''
    def _convert_single_map_to_numpy(single_map):
        for k, v in single_map.items():
            if isinstance(v, (torch.cuda.FloatTensor, torch.FloatTensor, Variable)):
                single_map[k] = to_data(v).cpu().numpy()

        return single_map

    def _convert_to_numpy(map_list):
        if not isinstance(map_list, (tuple, list)):
            return _convert_single_map_to_numpy(map_list)

        for i in range(len(map_list)):
            map_list[i] = _convert_single_map_to_numpy(map_list[i])

        return map_list

    # convert the maps with torch tensors to numpy for saving
    train_results_map = _convert_to_numpy(train_results_map)
    valid_results_map = _convert_to_numpy(valid_results_map)
    test_results_map = _convert_to_numpy(test_results_map)

    # dump results into the output directory
    base_output_dir = os.path.join(args.output_dir, args.exp_name)
    check_or_create_dir(base_output_dir)

    # TODO: fix pandas writing the csv's as strings
    #pd.DataFrame(train_results_map).to_csv(os.path.join(base_output_dir, 'train.csv'), index=False)
    #pd.DataFrame(valid_results_map).to_csv(os.path.join(base_output_dir, 'valid.csv'), index=False)
    #pd.DataFrame(test_results_map).to_csv(os.path.join(args.output_dir, 'test.csv'))

    # for simplicity we save each of the lamba values as a separate CSV
    def _append_csv_with_prefix(single_map, prefix='test'):
        for k, v in single_map.items():
            filename = os.path.join(base_output_dir, "{}_{}.csv".format(prefix, k))
            append_to_csv(v, filename)

    if isinstance(train_results_map, (list, tuple)):
        for i, lbda in enumerate(lambdas):
            _append_csv_with_prefix(train_results_map[i],
                                    prefix='train{}'.format(lbda))
            _append_csv_with_prefix(valid_results_map[i],
                                    prefix='valid{}'.format(lbda))
    else:
        _append_csv_with_prefix(train_results_map, "train")
        _append_csv_with_prefix(valid_results_map, "valid")

    _append_csv_with_prefix(test_results_map)

    # write the configuration as a json
    config_filename = os.path.join(base_output_dir, 'config.json')
    with open(config_filename, 'w') as fp:
        json.dump(vars(args), fp)





if __name__ == "__main__":
    # handle randomness / non-randomness
    if args.seed is not None:
        print("setting seed %d" % args.seed)
        np.random.seed(args.seed)
        torch.manual_seed_all(args.seed)

    # print out the current config
    print(pprint.PrettyPrinter(indent=4).pformat(vars(args)))

    # random seed for reproducibility
    torch.manual_seed(2018)

    # run either random feature baseline
    # or srf, default is srf
    srf_run(args)

