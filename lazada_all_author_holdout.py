"""CPM four-module entry fixed to author layer imports; no tracking repair.

The existing four module switches, data processing and training recipe are retained.
This is the integrated model in author layer mode, not the untouched GitHub script.
"""
import argparse
import os

# [AUTHOR 1] Fixed entry: ignore an inherited tracked-mode environment.
os.environ["CPM_LAYER_MODE"] = "author"


def configure_environment():
    parser = argparse.ArgumentParser(description=__doc__)
    options = (
        ("gate", "CPM_GATE", "treatment", ("treatment", "user")),
        ("cross", "CPM_CROSS", "0", ("0", "1")),
        ("aux", "CPM_AUX", "off", ("off", "x", "esn", "full")),
        ("flex", "CPM_FLEX", "off", ("off", "on")),
    )
    for name, variable, default, choices in options:
        flags = ["--" + name]
        if "_" in name:
            flags.append("--" + name.replace("_", "-"))
        parser.add_argument(*flags, choices=choices, default=os.environ.get(variable, default))
    parser.add_argument("--epochs", type=int, default=os.environ.get("CPM_EPOCHS"))
    parser.add_argument("--seed", type=int, default=os.environ.get("CPM_SEED", "42"))
    parser.add_argument("--pred_batch_size", "--pred-batch-size", type=int,
                        default=os.environ.get("CPM_PRED_BATCH_SIZE", "4096"))
    for name, variable, default in (
        ("flex_lambda", "CPM_FLEX_LAMBDA", "0.001"),
        ("lambda_x", "CPM_LAMBDA_X", "0.1"),
        ("lambda_e", "CPM_LAMBDA_E", "0.1"),
        ("lambda_es", "CPM_LAMBDA_ES", "0.1"),
    ):
        parser.add_argument("--" + name, "--" + name.replace("_", "-"),
                            type=float, default=os.environ.get(variable, default))
    for name, variable in (
        ("run_dir", "CPM_RUN_DIR"), ("raw_path", "CPM_RAW_PATH"),
        ("train_path", "CPM_LAZADA_TRAIN"), ("test_path", "CPM_LAZADA_TEST"),
    ):
        parser.add_argument("--" + name, "--" + name.replace("_", "-"),
                            default=os.environ.get(variable))
    arguments = parser.parse_args()
    if arguments.epochs is None or arguments.epochs <= 0:
        parser.error("Set a positive --epochs or CPM_EPOCHS; the paper's total epoch budget is unconfirmed")
    for name, variable, _, _ in options:
        os.environ[variable] = getattr(arguments, name)
    mapping = {
        "epochs": "CPM_EPOCHS", "seed": "CPM_SEED", "pred_batch_size": "CPM_PRED_BATCH_SIZE",
        "flex_lambda": "CPM_FLEX_LAMBDA", "lambda_x": "CPM_LAMBDA_X",
        "lambda_e": "CPM_LAMBDA_E", "lambda_es": "CPM_LAMBDA_ES",
        "run_dir": "CPM_RUN_DIR", "raw_path": "CPM_RAW_PATH",
        "train_path": "CPM_LAZADA_TRAIN", "test_path": "CPM_LAZADA_TEST",
    }
    for name, variable in mapping.items():
        value = getattr(arguments, name)
        if value is not None:
            os.environ[variable] = str(value)


if __name__ == "__main__":
    configure_environment()


import pandas as pd
import numpy as np
from sklearn.metrics import auc
from sklearn.utils.extmath import stable_cumsum
from sklearn.utils.validation import check_consistent_length
from sklearn.metrics import make_scorer
from keras.models import load_model
import os
import random
import datetime
# [新增 A] 记录运行设置。
import json
import hashlib
from pathlib import Path
import tensorflow as tf
from tensorflow.python.keras import backend as K
from tensorflow.keras.metrics import AUC, Precision, Recall, MeanSquaredError
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import layers
from tensorflow.keras.layers import Dense, Input, Dropout, Layer, Concatenate, Flatten, Add, MultiHeadAttention, \
    Bidirectional, GRU, Attention, GlobalAveragePooling1D
from tensorflow.keras.models import Model
from tensorflow.keras import regularizers, optimizers
from keras.layers.core import Lambda

try:
    from tensorflow.python.ops.init_ops_v2 import Zeros, Ones, glorot_normal
except ImportError:
    from tensorflow.python.ops.init_ops import Zeros, Ones, glorot_normal_initializer as glorot_normal

from tensorflow.python.keras.layers import Layer, Dropout

try:
    from tensorflow.python.keras.layers import BatchNormalization
except ImportError:
    BatchNormalization = tf.keras.layers.BatchNormalization
from tensorflow.python.keras.regularizers import l2

import tensorflow as tf

try:
    from tensorflow.python.ops.init_ops import Zeros
except ImportError:
    from tensorflow.python.ops.init_ops_v2 import Zeros
from tensorflow.python.keras.layers import Layer, Activation

try:
    from tensorflow.python.keras.layers import BatchNormalization
except ImportError:
    BatchNormalization = tf.keras.layers.BatchNormalization

try:
    unicode
except NameError:
    unicode = str

# [整合 1] 四项开关互相独立；默认全部关闭。
CPM_IMPLEMENTATION = "cpm_four_modules_v1_lazada_train_validation_holdout"
CPM_GATE = os.environ.get("CPM_GATE", "treatment").lower()
CPM_CROSS = os.environ.get("CPM_CROSS", "0").lower()
CPM_AUX = os.environ.get("CPM_AUX", "off").lower()
CPM_FLEX = os.environ.get("CPM_FLEX", "off").lower()
CPM_LAYER_MODE = "author"  # [AUTHOR 2] Fixed; no mode switch.
CPM_SEED = int(os.environ.get("CPM_SEED", "42"))
CPM_PRED_BATCH_SIZE = int(os.environ.get("CPM_PRED_BATCH_SIZE", "4096"))
CPM_FLEX_LAMBDA = float(os.environ.get("CPM_FLEX_LAMBDA", "0.001"))
CPM_AUX_HIDDEN = 32
CPM_AUX_WEIGHTS = {
    "x": float(os.environ.get("CPM_LAMBDA_X", "0.1")),
    "e": float(os.environ.get("CPM_LAMBDA_E", "0.1")),
    "es": float(os.environ.get("CPM_LAMBDA_ES", "0.1")),
}
for variable, value, choices in (
    ("CPM_GATE", CPM_GATE, {"treatment", "user"}),
    ("CPM_CROSS", CPM_CROSS, {"0", "1"}),
    ("CPM_AUX", CPM_AUX, {"off", "x", "esn", "full"}),
    ("CPM_FLEX", CPM_FLEX, {"off", "on"}),
):
    if value not in choices:
        raise ValueError(variable + " must be one of " + str(sorted(choices)))
if CPM_PRED_BATCH_SIZE <= 0:
    raise ValueError("CPM_PRED_BATCH_SIZE must be positive")
if not all(np.isfinite(value) and value >= 0
           for value in list(CPM_AUX_WEIGHTS.values()) + [CPM_FLEX_LAMBDA]):
    raise ValueError("Loss coefficients must be finite and nonnegative")
CPM_USE_X = CPM_AUX in {"x", "full"}
CPM_USE_ESN = CPM_AUX in {"esn", "full"}
CPM_EFFECTIVE_FLEX_LAMBDA = CPM_FLEX_LAMBDA if CPM_FLEX == "on" else 0.0
# [AUTHOR 3] Keep the preceding private Keras Layer/Activation/Dropout imports.
# Do not apply the public-layer override used by tracked mode.
random.seed(CPM_SEED)
tf.keras.utils.set_random_seed(CPM_SEED)
np.random.seed(CPM_SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'

CPM_DATASET = 'lazada'



def activation_layer(activation):
    if activation in ("dice", "Dice"):
        act_layer = Dice()
    elif isinstance(activation, (str, unicode)):
        act_layer = Activation(activation)
    elif issubclass(activation, Layer):
        act_layer = activation()
    else:
        raise ValueError(
            "Invalid activation,found %s.You should use a str or a Activation Layer Class." % (activation))
    return act_layer


def reduce_sum(input_tensor,
               axis=None,
               keep_dims=False,
               name=None,
               reduction_indices=None):
    try:
        return tf.reduce_sum(input_tensor,
                             axis=axis,
                             keep_dims=keep_dims,
                             name=name,
                             reduction_indices=reduction_indices)
    except TypeError:
        return tf.reduce_sum(input_tensor,
                             axis=axis,
                             keepdims=keep_dims,
                             name=name)


class CrossLayer(tf.keras.layers.Layer):
    def __init__(self, seed=2143, **kwargs):
        super().__init__(**kwargs)
        self.seed = seed

    def build(self, input_shape):
        dim = int(input_shape[0][-1])

        self.w = self.add_weight(
            name="cross_kernel",
            shape=(dim, 1),
            initializer=tf.keras.initializers.GlorotUniform(
                seed=self.seed
            ),
            trainable=True,
        )
        self.b = self.add_weight(
            name="cross_bias",
            shape=(dim,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        x0, xl = inputs
        return x0 * tf.matmul(xl, self.w) + self.b + xl

    def get_config(self):
        config = super().get_config()
        config.update(seed=self.seed)
        return config


def response_huber(y_true, response_pred):
    error = tf.cast(y_true, response_pred.dtype) - response_pred
    absolute_error = tf.abs(error)
    quadratic = tf.minimum(absolute_error, tf.cast(1.0, response_pred.dtype))
    return 0.5 * tf.square(quadratic) + (absolute_error - quadratic)  # delta=1

def cross_treat_loss(y_true, cross_response):
    y_true = tf.cast(y_true, cross_response.dtype)
    y, t = y_true[:, :1], y_true[:, 1:2]
    return tf.reduce_sum(t * response_huber(y, cross_response), axis=-1)

def cross_base_loss(y_true, cross_response):
    y_true = tf.cast(y_true, cross_response.dtype)
    y, t = y_true[:, :1], y_true[:, 1:2]
    return tf.reduce_sum((1.0 - t) * response_huber(y, cross_response), axis=-1)


class DNN(Layer):
    def __init__(self, hidden_units, activation='relu', l2_reg=0, dropout_rate=0, use_bn=False, output_activation=None,
                 seed=1024, **kwargs):
        self.hidden_units = hidden_units
        self.activation = activation
        self.l2_reg = l2_reg
        self.dropout_rate = dropout_rate
        self.use_bn = use_bn
        self.output_activation = output_activation
        self.seed = seed

        super(DNN, self).__init__(**kwargs)

    def build(self, input_shape):
        # if len(self.hidden_units) == 0:
        #     raise ValueError("hidden_units is empty")
        input_size = input_shape[-1]
        hidden_units = [int(input_size)] + list(self.hidden_units)
        self.kernels = [self.add_weight(name='kernel' + str(i),
                                        shape=(
                                            hidden_units[i], hidden_units[i + 1]),
                                        initializer=glorot_normal(
                                            seed=self.seed),
                                        regularizer=l2(self.l2_reg),
                                        trainable=True) for i in range(len(self.hidden_units))]
        self.bias = [self.add_weight(name='bias' + str(i),
                                     shape=(self.hidden_units[i],),
                                     initializer=Zeros(),
                                     trainable=True) for i in range(len(self.hidden_units))]
        if self.use_bn:
            self.bn_layers = [BatchNormalization() for _ in range(len(self.hidden_units))]

        self.dropout_layers = [Dropout(self.dropout_rate, seed=self.seed + i) for i in
                               range(len(self.hidden_units))]

        self.activation_layers = [activation_layer(self.activation) for _ in range(len(self.hidden_units))]

        if self.output_activation:
            self.activation_layers[-1] = activation_layer(self.output_activation)

        super(DNN, self).build(input_shape)  # Be sure to call this somewhere!

    def call(self, inputs, training=None, **kwargs):

        deep_input = inputs

        for i in range(len(self.hidden_units)):
            fc = tf.nn.bias_add(tf.tensordot(
                deep_input, self.kernels[i], axes=(-1, 0)), self.bias[i])

            if self.use_bn:
                fc = self.bn_layers[i](fc, training=training)
            try:
                fc = self.activation_layers[i](fc, training=training)
            except TypeError as e:  # TypeError: call() got an unexpected keyword argument 'training'
                print("make sure the activation function use training flag properly", e)
                fc = self.activation_layers[i](fc)

            fc = self.dropout_layers[i](fc, training=training)
            deep_input = fc

        return deep_input

    def compute_output_shape(self, input_shape):
        if len(self.hidden_units) > 0:
            shape = input_shape[:-1] + (self.hidden_units[-1],)
        else:
            shape = input_shape

        return tuple(shape)

    def get_config(self, ):
        config = {'activation': self.activation, 'hidden_units': self.hidden_units,
                  'l2_reg': self.l2_reg, 'use_bn': self.use_bn, 'dropout_rate': self.dropout_rate,
                  'output_activation': self.output_activation, 'seed': self.seed}
        base_config = super(DNN, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


# [FLEX修改 2] 只比较最终两层 Dense 的 kernel，不包含 bias。
# mean 是按 kernel 的元素数归一化的平方 Frobenius 距离。
def head_difference_mse(treat_kernel, base_kernel):
    return tf.reduce_mean(tf.square(treat_kernel - base_kernel))


def head_difference_penalty(treat_kernel, base_kernel, coefficient):
    return tf.cast(coefficient, treat_kernel.dtype) * head_difference_mse(treat_kernel, base_kernel)


class FactualLossMonitor(tf.keras.callbacks.Callback):
    """各模式均用相同的 factual Huber 调度，避免总损失尺度改变 LR。"""
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        for prefix in ("", "val_"):
            a, b = prefix + "treat_task_loss", prefix + "base_task_loss"
            if a not in logs or b not in logs:
                raise RuntimeError("Missing factual loss logs: " + a + ", " + b)
            logs[prefix + "factual_huber"] = float(logs[a] + logs[b])


# [FLEX修改 5] 记录每轮结束时的权重差异；不是整轮 batch penalty 的平均。
class HeadDifferenceMonitor(tf.keras.callbacks.Callback):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        state = self.owner.head_snapshot()
        logs["epoch_end_head_difference_mse"] = state["difference_mse"]
        logs["epoch_end_head_penalty"] = state["weighted_penalty"]


def DataRead(data, batch_size):
    features_datas = data[0]
    labels_datas = data[1]
    treat_datas = data[2]
    # print("file_name_li", file_name_li)
    print("treat_datas", treat_datas)
    if len(features) > 1:
        while True:
            num_samples = features_datas.shape[0]
            # yield吐出数据
            for offset in range(0, num_samples, batch_size):
                common_feats_input_data = []
                batch_df = features_datas.iloc[offset:offset + batch_size]
                for col in features:
                    common_feats_input_data.append(np.array(batch_df[col].tolist()))
                #                 common_feats_input_data.append(treat_datas.iloc[offset:offset + batch_size].values)
                mask = treat_datas.iloc[offset:offset + batch_size].values
                label = labels_datas.iloc[offset:offset + batch_size].values
                common_feats_input_data.append(mask)
                # [修改 D] 原两项标签保留；新增标签都只由已观测的 Y、T 构造。
                label = np.asarray(label, dtype="float32").reshape(-1, 1)
                mask = np.asarray(mask, dtype="float32").reshape(-1, 1)
                targets = {
                    "treat_task": label * mask,
                    "base_task": label * (1.0 - mask),
                }
                if CPM_USE_ESN:
                    targets.update({"aux_propensity": mask,
                                    "aux_estr": label * mask,
                                    "aux_escr": label * (1.0 - mask)})
                if CPM_USE_X:
                    observed = np.concatenate([label, mask], axis=1)
                    targets.update({"aux_cross_treat": observed,
                                    "aux_cross_base": observed})
                yield common_feats_input_data, targets
    else:
        raise FileExistsError(f'【{data_path}】file is empty!')


class UpliftModel:
    def __init__(self, embedding_dim, seq_len, batch_size, train_data_size, valid_data_size, train, test):
        self.embedding_dim = embedding_dim
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.train_data_size = train_data_size
        self.valid_data_size = valid_data_size
        self.train = train
        self.test = test

    def mlp_1(self, input_emb, task_type):
        # [修改 E] 两个固定处理条件复用同一组 guidance/indicator MLP 权重。
        hidden = Dense(64, activation='relu', name=task_type + '_hidden1')
        output = Dense(32, activation='sigmoid', name=task_type + '_out')
        if isinstance(input_emb, (list, tuple)):
            return [output(hidden(value)) for value in input_emb]
        return output(hidden(input_emb))

    def mtl_module4(self, mlp_inputs, task_names, masks, indicator_emb, gate_emb):
        expert_outs = []
        # [FLEX] 保留原 DNN 引用用于更新审计；初始化不变。
        self.custom_dnn_layers = []
        self.output_head_layers = []  # [FLEX修改 3] 保留两路可训练 Dense 引用。
        self.response_logits = []
        self.response_means = []
        expert_dnn_hidden_units = (128, 64)
        dnn_dropout = 0
        dnn_activation = 'relu'
        l2_reg_dnn = 0
        dnn_use_bn = False
        num_experts = 3
        for i in range(num_experts):
            expert_layer = DNN(expert_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                               name='expert_' + str(i))
            self.custom_dnn_layers.append(expert_layer)  # [新增 F]
            expert_outs.append(expert_layer(mlp_inputs))

        expert_concat = Lambda(lambda x: tf.stack(x, axis=1))(expert_outs)  # None,num_experts,dim

        # [整合 2 / GATE] 共享一个用户投影；辅助模式的两种处理条件分别拼接 guidance。
        self.gate_layers = []
        self.gate_outputs = {}
        self.expert_outputs = expert_concat
        gate_features = gate_emb
        if CPM_GATE == "user":
            user_projection = Dense(
                32, activation="relu", name="user_gate_projection",
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=CPM_SEED + 1701),
            )
            self.gate_layers.append(user_projection)
            user_gate_emb = user_projection(mlp_inputs)
            if isinstance(gate_emb, (list, tuple)):
                gate_features = [
                    Concatenate(axis=-1, name="user_guidance_concat_" + task)([user_gate_emb, guidance])
                    for task, guidance in zip(task_names, gate_emb)
                ]
            else:
                gate_features = Concatenate(axis=-1, name="user_guidance_concat")(
                    [user_gate_emb, gate_emb])

        mmoe_outs = []
        gate_dnn_hidden_units = ()
        for i in range(2):  # one mmoe layer: nums_tasks = num_gates
            # build gate layers
            gate_input = DNN(gate_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                             name='gate_' + task_names[i])(
                                 gate_features[i] if isinstance(gate_features, (list, tuple)) else gate_features)
            gate_layer = Dense(num_experts, use_bias=False, activation='softmax',
                               name='gate_softmax_' + task_names[i])
            self.gate_layers.append(gate_layer)
            gate_out = gate_layer(gate_input)
            self.gate_outputs[task_names[i]] = gate_out
            gate_out = Lambda(lambda x: tf.expand_dims(x, axis=-1))(gate_out)

            # gate multiply the expert
            gate_mul_expert = Lambda(lambda x: reduce_sum(x[0] * x[1], axis=1, keep_dims=False),
                                     name='gate_mul_expert_' + task_names[i])([expert_concat, gate_out])
            mmoe_outs.append(gate_mul_expert)

        task_outs = []
        tower_dnn_hidden_units = (32,)
        for i, (task_name, mmoe_out, mask) in enumerate(zip(task_names, mmoe_outs, masks)):  # [修改 G]
            # build tower layer
            tower_layer = DNN(tower_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                              name='tower_' + task_name)
            self.custom_dnn_layers.append(tower_layer)  # [新增 F]
            tower_output_tmp = tower_layer(mmoe_out)
            indicator = indicator_emb[i] if isinstance(indicator_emb, (list, tuple)) else indicator_emb
            tower_output = indicator * tower_output_tmp
            # [FLEX修改 3] 前向仍为原 Dense + Softplus；仅增加引用，不新增参数。
            output_head = Dense(1, activation=None, name=f'{task_name}_task_out')
            self.output_head_layers.append(output_head)
            logit = output_head(tower_output)
            output = layers.Activation('softplus', name=f'{task_name}_response')(logit)
            self.response_logits.append(logit)
            self.response_means.append(output)

            #         logit = Dense(1, use_bias=False)(tower_output)
            task_outs.append(tf.keras.layers.multiply([output, mask], name=f'{task_name}_task'))
        return task_outs

    def build_model(self):
        self.feature_layers = []
        self.auxiliary_layers = []
        uplift_feats_sparse_inputs_li = []
        uplift_feats_sparse_embeddings_li = []
        for idx, feat in enumerate(features):
            input_layer = Input(shape=(1,), name=feat + '_input')
            dim = 100
            denominator = max(1e-8, denominators[idx])
            input_t = input_layer / denominator * dim
            input_int = tf.minimum(tf.maximum(tf.cast(input_t, tf.int32), 0), dim)

            embedding = layers.Embedding(input_dim=dim + 1, output_dim=self.embedding_dim, mask_zero=True,
                                         name=feat + '_embedding')(input_int)
            uplift_feats_sparse_inputs_li.append(input_layer)
            uplift_feats_sparse_embeddings_li.append(embedding)
        tf.print("==*== uplift_feats_sparse[0] embedding shape = ", uplift_feats_sparse_embeddings_li[0].shape)

        treat_mask = Input(shape=(1,), name='exp_name_input')
        # [修改 I] 共享一个 treatment embedding；辅助模式分别查询固定 t=1/0。
        treatment_lookup = layers.Embedding(input_dim=2, output_dim=self.embedding_dim * 4,
                                            mask_zero=True, name='treat_embedding')
        if CPM_AUX == "off":
            treat_embedding = treatment_lookup(treat_mask)
        else:
            fixed_one = Lambda(lambda t: tf.ones_like(t), name="condition_t1")(treat_mask)
            fixed_zero = Lambda(lambda t: tf.zeros_like(t), name="condition_t0")(treat_mask)
            treat_embedding = [treatment_lookup(fixed_one), treatment_lookup(fixed_zero)]
        uplift_feats_sparse_inputs_li.append(treat_mask)
        concat_embedding = Concatenate(axis=1)(uplift_feats_sparse_embeddings_li)
        tf.print('==*== concat_embedding shape = ', concat_embedding.shape)

        mlp_inputs = Flatten()(concat_embedding)
        # [整合 3 / CROSS] 沿用单层向量 Cross；开启后专家、用户投影和辅助分支读取拼接表示。
        if CPM_CROSS == "1":
            cross_layer = CrossLayer(seed=CPM_SEED + 2101, name="feature_cross")
            self.feature_layers.append(cross_layer)
            cross_output = cross_layer([mlp_inputs, mlp_inputs])
            mlp_inputs = Concatenate(axis=-1, name="original_cross_concat")([mlp_inputs, cross_output])
        self.user_representation_dim = int(mlp_inputs.shape[-1])
        # [修改 I] 固定条件共用 MLP，不另建两套 treatment 参数。
        flat_treatment = ([Flatten()(value) for value in treat_embedding]
                          if isinstance(treat_embedding, list) else Flatten()(treat_embedding))
        indicator_emb = self.mlp_1(flat_treatment, 'indicator_emb')
        guide_emb = self.mlp_1(flat_treatment, 'guide_emb')
        tf.print('==*== mlp_inputs shape = ', mlp_inputs.shape)

        task_outputs = self.mtl_module4(mlp_inputs, ["treat", "base"],
                                        [treat_mask, tf.ones_like(treat_mask) - treat_mask], indicator_emb, guide_emb)

        tf.print('==*== task_1_outputs shape= {} '.format(task_outputs[0].shape))
        # [新增 J 开始] 按模式增加 MLP；仅输入 X，不输入实际 T/guidance。
        # 推理视图始终保留原来的两个 mask 输出接口。
        self.prediction_model = Model(inputs=uplift_feats_sparse_inputs_li,
                                      outputs=task_outputs, name="cpm_prediction")
        all_outputs = list(task_outputs)
        diagnostics = {"mu1": self.response_means[0], "mu0": self.response_means[1]}

        def auxiliary_head(name, activation, seed):
            hidden = Dense(CPM_AUX_HIDDEN, activation="relu", name=name + "_hidden",
                           kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed))
            output = Dense(1, activation=activation, name=name,
                           kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 1))
            self.auxiliary_layers.extend([hidden, output])
            return output(hidden(mlp_inputs))

        if CPM_USE_ESN:
            # [SP修改 4] e 仍是概率；乘积作为联合事件条件均值的回归估计。
            # aux_estr/escr 使用 Huber，允许中间预测暂时超出 [0,1]。
            propensity = auxiliary_head("aux_propensity", "sigmoid", CPM_SEED + 3001)
            estr = Lambda(lambda xs: xs[0] * xs[1], name="aux_estr")(
                [propensity, self.response_means[0]])
            escr = Lambda(lambda xs: (1.0 - xs[0]) * xs[1], name="aux_escr")(
                [propensity, self.response_means[1]])
            all_outputs.extend([propensity, estr, escr])
            diagnostics["e"] = propensity

        if CPM_USE_X:
            # [SP修改 5] d 是响应尺度上的有符号偏移，不是 logit。
            # 必须使用固定 t=1/0 条件下、未经事实 mask 的 Softplus 响应。
            delta = auxiliary_head("aux_effect_delta", None, CPM_SEED + 4001)
            cross_treat = layers.Add(name="aux_cross_treat")([self.response_means[1], delta])
            cross_base = layers.Subtract(name="aux_cross_base")([self.response_means[0], delta])
            all_outputs.extend([cross_treat, cross_base])
            diagnostics["delta_response"] = delta
            diagnostics["cross_treat_response"] = cross_treat
            diagnostics["cross_base_response"] = cross_base

        self.diagnostic_model = Model(inputs=uplift_feats_sparse_inputs_li,
                                      outputs=diagnostics, name="cpm_diagnostics")
        model = Model(inputs=uplift_feats_sparse_inputs_li, outputs=all_outputs,
                      name="cpm_" + CPM_AUX)
        self.gate_probe_model = Model(inputs=uplift_feats_sparse_inputs_li,
                                      outputs=dict(self.gate_outputs, experts=self.expert_outputs))
        self.head_kernel_pair = (self.output_head_layers[0].kernel, self.output_head_layers[1].kernel)
        registered = {id(variable) for variable in model.trainable_variables}
        if not all(id(variable) in registered for variable in self.head_kernel_pair):
            raise RuntimeError("Both output kernels must be optimizer-trainable")
        # [整合 4 / FLEX] 从当前权重计算正则；不因辅助输出改变正则对象。
        if CPM_EFFECTIVE_FLEX_LAMBDA > 0:
            treat_kernel, base_kernel = self.head_kernel_pair
            model.add_loss(lambda: head_difference_penalty(
                treat_kernel, base_kernel, CPM_EFFECTIVE_FLEX_LAMBDA))
        model.summary()
        return model

    def get_loss(self, y_true, y_pred):
        #       loss = tf.compat.v1.losses.log_loss(y_pred, y_true)
        weights = tf.reshape(self.treat_mask, (-1, 1))
        mse = tf.square(y_true - y_pred)
        weighted_loss = mse * weights
        return tf.reduce_mean(weighted_loss)

    def get_loss2(self, y_true, y_pred):
        #       loss = tf.compat.v1.losses.log_loss(y_pred, y_true)
        treat_mask2 = (tf.ones_like(self.treat_mask) - self.treat_mask)
        weights = tf.reshape(treat_mask2, (-1, 1))
        mse = tf.square(y_true - y_pred)
        weighted_loss = mse * weights
        return tf.reduce_mean(weighted_loss)

    def get_loss3(self, y_true, y_pred):
        #       loss = tf.compat.v1.losses.log_loss(y_pred, y_true)
        loss_layer = WeightedLossLayer()
        weights = tf.reshape(self.treat_mask, (-1, 1))
        mse = tf.square(y_true - y_pred)
        weighted_loss = mse * weights
        return tf.reduce_mean(weighted_loss)

    def get_data(self):
        train_data = DataRead(self.train, batch_size=self.batch_size)
        valid_data = DataRead(self.test, batch_size=self.batch_size)
        return train_data, valid_data

    def model_conf(self):
        train_date = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        # [修改 K] 每次运行单独保存，避免不同消融混用权重。
        # [GATE修改 5] 目录标记 gate 与软共享模式，避免混用权重。
        default_dir = "runs/lazada_gate_{}_cross_{}_aux_{}_flex_{}_{}_seed{}_{}".format(
            CPM_GATE, CPM_CROSS, CPM_AUX, CPM_FLEX, CPM_LAYER_MODE, CPM_SEED,
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        checkpoint_path = os.environ.get("CPM_RUN_DIR", default_dir)
        self.run_dir = Path(checkpoint_path)
        if self.run_dir.exists() and any(self.run_dir.iterdir()):
            raise FileExistsError("Use a new CPM_RUN_DIR: " + str(self.run_dir))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if os.path.isdir(checkpoint_path) is not True:
            os.mkdir(checkpoint_path)
        print('--- train date = ', train_date)
        print("RUN_DIR=" + str(self.run_dir.resolve()), flush=True)  # [FLEX] 明确结果位置。

        # 设置损失权重
        self.loss_weights = {
            'treat_task': 1.0,
            'base_task': 1.0
        }

        self.metrics = {
            'treat_task': [MeanSquaredError()],
            'base_task': [MeanSquaredError()]
        }

        self.checkpoint_callback = ModelCheckpoint(
            filepath=checkpoint_path + '/epoch_{epoch:02d}.h5',  # 模型文件保存路径
            save_weights_only=True,  # 是否只保存模型权重
            save_freq='epoch'  # 保存频率
        )

        self.reduce_lr_callback = ReduceLROnPlateau(
            monitor='val_factual_huber',  # [修改 L] 各模式按同一个原始事实损失调度
            factor=0.6,  # 学习率减少的因子，new_lr = lr * factor
            patience=2,  # 没有改进的 epoch 数
            min_lr=1e-6,  # 学习率的下限
            verbose=1  # 输出学习率变化信息
        )

    # [FLEX修改 4] 原事实 Huber 与优化器不变；正则由 model.add_loss 自动合入。
    def compile_model(self, model):
        loss = {"treat_task": "huber", "base_task": "huber"}
        weights = {"treat_task": 1.0, "base_task": 1.0}
        if CPM_USE_ESN:
            # [SP修改 6] 只有倾向分 e 使用 BCE；响应及联合响应使用 Huber。
            loss.update({"aux_propensity": "binary_crossentropy",
                         "aux_estr": tf.keras.losses.Huber(delta=1.0),
                         "aux_escr": tf.keras.losses.Huber(delta=1.0)})
            weights.update({"aux_propensity": CPM_AUX_WEIGHTS["e"],
                            "aux_estr": CPM_AUX_WEIGHTS["es"], "aux_escr": CPM_AUX_WEIGHTS["es"]})
        if CPM_USE_X:
            loss.update({"aux_cross_treat": cross_treat_loss, "aux_cross_base": cross_base_loss})
            weights.update({"aux_cross_treat": CPM_AUX_WEIGHTS["x"],
                            "aux_cross_base": CPM_AUX_WEIGHTS["x"]})
        model.compile(optimizer=optimizers.Adam(lr=0.001), loss=loss,
                      loss_weights=weights, metrics=self.metrics)
        self.actual_loss_weights = weights

    def flex_metadata(self):
        return {
            "mode": CPM_FLEX,
            "requested_lambda": CPM_FLEX_LAMBDA,
            "effective_lambda": CPM_EFFECTIVE_FLEX_LAMBDA,
            "scope": "treat_task_out.kernel - base_task_out.kernel",
            "reduction": "mean_squared_kernel_difference",
            "elements_per_kernel": int(np.prod(self.head_kernel_pair[0].shape)),
            "bias_regularized": False,
            "new_trainable_parameters": 0,
            "source": "On Inductive Biases for Heterogeneous Treatment Effect Estimation, Eq.(3), restricted adaptation",
        }

    # [GATE新增 7] 记录输入、参数增量及同处理下不同用户的 gate 变化。
    def gate_metadata(self):
        input_dim = self.user_representation_dim
        return {
            "mode": CPM_GATE,
            "user_input_dim": input_dim,
            "projection_dim": 32 if CPM_GATE == "user" else 0,
            "guidance_dim": 32,
            "gate_input_dim": 64 if CPM_GATE == "user" else 32,
            "new_trainable_parameters": (input_dim * 32 + 32 + 2 * 32 * 3)
                                        if CPM_GATE == "user" else 0,
            "uses_labels_as_inputs": False,
        }

    def cross_metadata(self):
        input_dim = len(features) * self.embedding_dim
        return {
            "enabled": CPM_CROSS == "1", "mode": CPM_CROSS,
            "layers": 1 if CPM_CROSS == "1" else 0,
            "input_dim": input_dim, "output_dim": self.user_representation_dim,
            "formula": "x0 * (xl @ w) + b + xl; concatenate with x0",
            "new_trainable_parameters": 2 * input_dim if CPM_CROSS == "1" else 0,
        }

    def aux_metadata(self):
        return {
            "mode": CPM_AUX, "cross_response_enabled": CPM_USE_X,
            "propensity_joint_enabled": CPM_USE_ESN, "hidden_dim": CPM_AUX_HIDDEN,
            "requested_loss_weights": dict(CPM_AUX_WEIGHTS),
            "response_activation": "softplus", "response_loss": "huber_delta_1",
            "propensity_activation": "sigmoid", "propensity_loss": "binary_crossentropy",
            "effect_activation": "linear", "cross_space": "response",
            "response_conditioning": "fixed_t1_t0" if CPM_AUX != "off" else "observed_treatment",
            "uses_labels_as_inputs": False,
            "new_trainable_parameters": int(sum(np.prod(v.shape)
                                                for layer in self.auxiliary_layers
                                                for v in layer.trainable_weights)),
        }

    def experiment_config(self):
        paths = {}
        for name in ("raw_path", "tmp_train_path", "tmp_test_path"):
            if name in globals():
                paths[name] = str(globals()[name])
        return {
            "implementation": CPM_IMPLEMENTATION, "dataset": CPM_DATASET,
            "gate": self.gate_metadata(), "cross": self.cross_metadata(),
            "aux": self.aux_metadata(), "flex": self.flex_metadata(),
            "layer_mode": CPM_LAYER_MODE, "seed": CPM_SEED,
            "epochs": int(os.environ.get("CPM_EPOCHS", "0")),
            "batch_size": self.batch_size, "embedding_dim": self.embedding_dim,
            "learning_rate": 0.001, "lr_factor": 0.6, "lr_patience": 2,
            "lr_monitor": "val_factual_huber", "min_lr": 1e-6,
            "early_stopping": False, "response_activation": "softplus",
            "paths": paths, "pred_batch_size": CPM_PRED_BATCH_SIZE,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "runtime": {"tensorflow": tf.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        }

    def audited_layers(self):
        return self.custom_dnn_layers + self.output_head_layers + self.gate_layers + self.feature_layers + self.auxiliary_layers

    def gate_snapshot(self, max_rows=256):
        # 固定取训练集前 max_rows 行，不读取 test，也不按诊断结果选模型。
        frame = self.train[0].iloc[:max_rows]
        x = [frame[feature].to_numpy(dtype="float32").reshape(-1, 1) for feature in features]
        summary = {"rows": len(frame), "source": "first training rows", "fixed_treatment": {}}
        for treatment in (0, 1):
            inputs = x + [np.full((len(frame), 1), treatment, dtype="float32")]
            values = self.gate_probe_model(inputs, training=False)
            condition = {}
            for task in ("treat", "base"):
                gate = values[task].numpy().astype('float64')
                condition[task] = {
                    "mean_weights": gate.mean(axis=0).astype(float).tolist(),
                    "across_user_std": gate.std(axis=0).astype(float).tolist(),
                    "max_row_sum_error": float(np.max(np.abs(gate.sum(axis=1) - 1.0))),
                }
            summary["fixed_treatment"][str(treatment)] = condition
        experts = values["experts"].numpy()
        summary["max_expert_pair_abs_difference"] = max(
            float(np.max(np.abs(experts[:, i, :] - experts[:, j, :])))
            for i in range(3) for j in range(i + 1, 3))
        return summary

    def head_snapshot(self):
        treat_kernel, base_kernel = self.head_kernel_pair
        return {
            "difference_mse": float(head_difference_mse(treat_kernel, base_kernel).numpy()),
            "weighted_penalty": float(head_difference_penalty(
                treat_kernel, base_kernel, CPM_EFFECTIVE_FLEX_LAMBDA).numpy()),
        }

    def tracking_report(self, model):
        registered = {id(v) for v in model.trainable_variables}
        report = {}
        for layer in self.audited_layers():
            report[layer.name] = {
                "variables": len(layer.trainable_weights),
                "all_registered": all(id(v) in registered for v in layer.trainable_weights),
            }
        # [GATE新增 6] 不论 layer_mode，新增 gate 必须登记到优化器。
        if not all(report[layer.name]["all_registered"]
                   for layer in self.gate_layers + self.feature_layers + self.auxiliary_layers):
            raise RuntimeError("Added module variables are not registered: " + str(report))
        # [AUTHOR 4] Record original DNN registration without repairing it.
        return report

    def update_report(self, before):
        return {layer.name: {v.name: float(np.max(np.abs(v.numpy() - before[id(v)])))
                            for v in layer.trainable_weights}
                for layer in self.audited_layers()}
    # [新增 M 结束]

    def model_train(self):
        gpus = tf.config.experimental.list_physical_devices('GPU')

        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            #                 tf.config.experimental.set_visible_devices(gpus[1], 'GPU')
            #                 tf.config.experimental.set_memory_growth(gpus[1], True)
            except RuntimeError as e:
                print(e)

        strategy = tf.distribute.MirroredStrategy()
        train_data, valid_data = self.get_data()
        valid_data = DataRead(self.test, batch_size=self.batch_size)
        with strategy.scope():
            self.model_conf()
            model = self.build_model()
            self.compile_model(model)
            (self.run_dir / "config.json").write_text(
                json.dumps(self.experiment_config(), indent=2, ensure_ascii=False), encoding="utf-8")
            (self.run_dir / "source.py").write_bytes(Path(__file__).read_bytes())
            tracking = self.tracking_report(model)
            before = {id(v): v.numpy().copy()
                      for layer in self.audited_layers()
                      for v in layer.trainable_weights}
            print("CPM_EXPERIMENT=" + json.dumps({
                "implementation": CPM_IMPLEMENTATION,
                "aux": CPM_AUX, "layer_mode": CPM_LAYER_MODE, "seed": CPM_SEED,
                "response_activation": "softplus", "flex": self.flex_metadata(),
                "gate": self.gate_metadata(), "cross": self.cross_metadata(),
                "auxiliary": self.aux_metadata(),
                "pred_batch_size": CPM_PRED_BATCH_SIZE,
                "loss_weights": self.actual_loss_weights,
                "trainable_parameters": int(sum(np.prod(v.shape) for v in model.trainable_variables)),
                "variable_tracking": tracking}, ensure_ascii=False), flush=True)
            steps_per_epoch_train = self.train_data_size // self.batch_size
            steps_per_epoch_valid = self.valid_data_size // self.batch_size
            print(train_data)
            # history = model.fit(
            #     valid_data
            #     ,epochs=1
            #     ,steps_per_epoch=steps_per_epoch_valid
            #     ,validation_data = valid_data
            #     ,validation_steps=steps_per_epoch_valid
            #     ,verbose=1
            #     ,shuffle=True
            #     ,callbacks=[self.checkpoint_callback,self.reduce_lr_callback]
            # )

            epochs = int(os.environ["CPM_EPOCHS"])
            if epochs <= 0 or steps_per_epoch_train <= 0 or steps_per_epoch_valid <= 0:
                raise ValueError("Need positive epochs and at least one full batch per split")

            initial_head_state = self.head_snapshot()
            initial_gate_state = self.gate_snapshot()
            print("CPM_GATE_INITIAL=" + json.dumps(initial_gate_state), flush=True)
            if initial_gate_state["max_expert_pair_abs_difference"] < 1e-7:
                print("CPM_GATE_NOTE: Experts are identical on this probe. If they stay identical, "
                      "changing their mixture weights cannot meaningfully change predictions. "
                      "Layer tracking and expert initialization were not changed.", flush=True)
            history = model.fit(
                train_data,
                epochs=epochs,
                steps_per_epoch=steps_per_epoch_train,
                validation_data=valid_data,
                validation_steps=steps_per_epoch_valid,
                verbose=1,
                shuffle=True,
                callbacks=[
                    FactualLossMonitor(),  # [FLEX] 学习率仍只监控原事实 Huber。
                    HeadDifferenceMonitor(self),
                    self.checkpoint_callback,
                    self.reduce_lr_callback,
                    tf.keras.callbacks.CSVLogger(str(self.run_dir / "history.csv")),
                ],
            )

        # [新增 P] 保存真实运行设置、精确历史和变量更新；不按 test 选权重。
        model.save_weights(str(self.run_dir / "final.weights.h5"))
        updates = self.update_report(before)
        record = {
            "implementation": CPM_IMPLEMENTATION, "aux": CPM_AUX,
            "layer_mode": CPM_LAYER_MODE, "seed": CPM_SEED,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "loss_weights": self.actual_loss_weights, "flex": self.flex_metadata(),
            "gate": self.gate_metadata(), "cross": self.cross_metadata(),
            "auxiliary": self.aux_metadata(), "dataset": CPM_DATASET, "batch_size": self.batch_size,
            "trainable_parameters": int(sum(np.prod(variable.shape) for variable in model.trainable_variables)),
            "initial_gate_state": initial_gate_state, "final_gate_state": self.gate_snapshot(),
            "response_activation": "softplus", "pred_batch_size": CPM_PRED_BATCH_SIZE,
            "initial_head_state": initial_head_state, "final_head_state": self.head_snapshot(),
            "epochs": epochs, "optimizer_steps": int(model.optimizer.iterations.numpy()),
            "train_rows": int(self.train_data_size), "valid_rows": int(self.valid_data_size),
            "steps_per_epoch": int(steps_per_epoch_train),
            "validation_steps": int(steps_per_epoch_valid),
            "dataset": "lazada", "split_seed": CPM_SEED,
            "split_policy": "90/10 random split of the original training CSV; official test CSV held out",
            "validation_source": "train_split", "test_used_for_validation": False,
            "binning_statistics": "Fit-training feature maxima only",
            "train_path": tmp_train_path, "test_path": tmp_test_path,
            "step_policy": "Original repeating fixed-order generator and floor-division steps retained",
            "lr_monitor": "val_factual_huber", "early_stopping": False,
            "checkpoint_selection": "Final configured epoch; no test-based selection",
            "variable_tracking": tracking, "max_abs_updates": updates,
            "history": {k: [float(x) for x in v] for k, v in history.history.items()},
            "boundary": "Four historical extensions integrated with independent switches. Auxiliary supervision retains the Softplus adaptation and fixed response conditions. Author/tracked remains separate; expert seeds are unchanged. No full DESCN or FlexTENet claim.",
        }
        (self.run_dir / "training.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        (self.run_dir / "history.json").write_text(
            json.dumps(record["history"], indent=2), encoding="utf-8")
        print("TRAINING_RECORD=" + str((self.run_dir / "training.json").resolve()), flush=True)
        print("CPM_UPDATES=" + json.dumps(updates), flush=True)
        print("实际完成训练轮数:", len(history.epoch), flush=True)
        return model


# tmp_test_path = './lazada/lazada-test.csv'
# [Lazada 修改 U] 仅允许覆盖路径；仍读原 full_testset.csv。
tmp_test_path = os.environ.get("CPM_LAZADA_TEST", '/home/star/Disk1/dgliu/uplift/uplift/datax/lzd/full_testset.csv')
if not os.path.isfile(tmp_test_path):
    raise FileNotFoundError("Lazada test CSV not found: " + tmp_test_path)
if os.path.exists(tmp_test_path):
    print("exist")
    sampled_test_data = pd.read_csv(tmp_test_path)

# tmp_train_path = './lazada/lazada_train.csv'
# [Lazada 修改 U] 仅允许覆盖路径；仍读原 full_trainset.csv。
tmp_train_path = os.environ.get("CPM_LAZADA_TRAIN", '/home/star/Disk1/dgliu/uplift/uplift/datax/lzd/full_trainset.csv')
if not os.path.isfile(tmp_train_path):
    raise FileNotFoundError("Lazada train CSV not found: " + tmp_train_path)
if os.path.exists(tmp_train_path):
    print("exist")
    sampled_train_data = pd.read_csv(tmp_train_path)

# Reserve 10% of the original training CSV for validation.
# Keep the official test CSV untouched until final evaluation.
_split_rng = np.random.RandomState(CPM_SEED)
_split_indices = _split_rng.permutation(len(sampled_train_data))
_valid_count = int(len(sampled_train_data) * 0.1)
_valid_indices = _split_indices[:_valid_count]
_train_indices = _split_indices[_valid_count:]
df_train = sampled_train_data.iloc[_train_indices].copy()
df_val = sampled_train_data.iloc[_valid_indices].copy()
df_test = sampled_test_data

features = []
for i in range(83):
    features.append('f' + str(i))

x_train, y_train, treatment_train = df_train[features], df_train['label'], df_train['is_treat']
x_val, y_val, treatment_val = df_val[features], df_val['label'], df_val['is_treat']
x_test, y_test, treatment_test = df_test[features], df_test['label'], df_test['is_treat']

denominators = []
for fea in features:
    denominators.append(df_train[fea].max())


def qini_curve(y_true, uplift, treatment):
    """Compute Qini curve.

    For computing the area under the Qini Curve, see :func:`.qini_auc_score`.

    Args:
        y_true (1d array-like): Correct (true) binary target values.
        uplift (1d array-like): Predicted uplift, as returned by a model.
        treatment (1d array-like): Treatment labels.

    Returns:
        array (shape = [>2]), array (shape = [>2]): Points on a curve.

    See also:
        :func:`.uplift_curve`: Compute the area under the Qini curve.

        :func:`.perfect_qini_curve`: Compute the perfect Qini curve.

        :func:`.plot_qini_curves`: Plot Qini curves from predictions..

        :func:`.uplift_curve`: Compute Uplift curve.

    References:
        Nicholas J Radcliffe. (2007). Using control groups to target on predicted lift:
        Building and assessing uplift model. Direct Marketing Analytics Journal, (3):14–21, 2007.

        Devriendt, F., Guns, T., & Verbeke, W. (2020). Learning to rank for uplift modeling. ArXiv, abs/2002.05897.
    """

    check_consistent_length(y_true, uplift, treatment)
    #     check_is_binary(treatment)
    #     check_is_binary(y_true)
    y_true, uplift, treatment = np.array(y_true), np.array(uplift), np.array(treatment)

    desc_score_indices = np.argsort(uplift, kind="mergesort")[::-1]

    y_true = y_true[desc_score_indices]
    treatment = treatment[desc_score_indices]
    uplift = uplift[desc_score_indices]

    y_true_ctrl, y_true_trmnt = y_true.copy(), y_true.copy()

    y_true_ctrl[treatment == 1] = 0
    y_true_trmnt[treatment == 0] = 0

    distinct_value_indices = np.where(np.diff(uplift))[0]
    threshold_indices = np.r_[distinct_value_indices, uplift.size - 1]

    num_trmnt = stable_cumsum(treatment)[threshold_indices]
    y_trmnt = stable_cumsum(y_true_trmnt)[threshold_indices]

    num_all = threshold_indices + 1

    num_ctrl = num_all - num_trmnt
    y_ctrl = stable_cumsum(y_true_ctrl)[threshold_indices]

    curve_values = y_trmnt - y_ctrl * np.divide(num_trmnt, num_ctrl, out=np.zeros_like(num_trmnt), where=num_ctrl != 0)
    if num_all.size == 0 or curve_values[0] != 0 or num_all[0] != 0:
        # Add an extra threshold position if necessary
        # to make sure that the curve starts at (0, 0)
        num_all = np.r_[0, num_all]
        curve_values = np.r_[0, curve_values]

    return num_all, curve_values


def uplift_curve(y_true, uplift, treatment):
    """Compute Uplift curve.

    For computing the area under the Uplift Curve, see :func:`.uplift_auc_score`.

    Args:
        y_true (1d array-like): Correct (true) binary target values.
        uplift (1d array-like): Predicted uplift, as returned by a model.
        treatment (1d array-like): Treatment labels.

    Returns:
        array (shape = [>2]), array (shape = [>2]): Points on a curve.

    See also:
        :func:`.uplift_auc_score`: Compute normalized Area Under the Uplift curve from prediction scores.

        :func:`.perfect_uplift_curve`: Compute the perfect Uplift curve.

        :func:`.plot_uplift_curve`: Plot Uplift curves from predictions.

        :func:`.qini_curve`: Compute Qini curve.

    References:
        Devriendt, F., Guns, T., & Verbeke, W. (2020). Learning to rank for uplift modeling. ArXiv, abs/2002.05897.
    """

    check_consistent_length(y_true, uplift, treatment)
    #     check_is_binary(treatment)
    #     check_is_binary(y_true)

    y_true, uplift, treatment = np.array(y_true), np.array(uplift), np.array(treatment)

    desc_score_indices = np.argsort(uplift, kind="mergesort")[::-1]
    y_true, uplift, treatment = y_true[desc_score_indices], uplift[desc_score_indices], treatment[desc_score_indices]

    y_true_ctrl, y_true_trmnt = y_true.copy(), y_true.copy()

    y_true_ctrl[treatment == 1] = 0
    y_true_trmnt[treatment == 0] = 0

    distinct_value_indices = np.where(np.diff(uplift))[0]
    threshold_indices = np.r_[distinct_value_indices, uplift.size - 1]

    num_trmnt = stable_cumsum(treatment)[threshold_indices]
    y_trmnt = stable_cumsum(y_true_trmnt)[threshold_indices]

    num_all = threshold_indices + 1

    num_ctrl = num_all - num_trmnt
    y_ctrl = stable_cumsum(y_true_ctrl)[threshold_indices]

    curve_values = (np.divide(y_trmnt, num_trmnt, out=np.zeros_like(y_trmnt), where=num_trmnt != 0) -
                    np.divide(y_ctrl, num_ctrl, out=np.zeros_like(y_ctrl), where=num_ctrl != 0)) * num_all

    if num_all.size == 0 or curve_values[0] != 0 or num_all[0] != 0:
        # Add an extra threshold position if necessary
        # to make sure that the curve starts at (0, 0)
        num_all = np.r_[0, num_all]
        curve_values = np.r_[0, curve_values]

    return num_all, curve_values


def perfect_uplift_curve(y_true, treatment):
    """Compute the perfect (optimum) Uplift curve.

    This is a function, given points on a curve.  For computing the
    area under the Uplift Curve, see :func:`.uplift_auc_score`.

    Args:
        y_true (1d array-like): Correct (true) binary target values.
        treatment (1d array-like): Treatment labels.

    Returns:
        array (shape = [>2]), array (shape = [>2]): Points on a curve.

    See also:
        :func:`.uplift_curve`: Compute the area under the Qini curve.

        :func:`.uplift_auc_score`: Compute normalized Area Under the Uplift curve from prediction scores.

        :func:`.plot_uplift_curve`: Plot Uplift curves from predictions.
    """

    check_consistent_length(y_true, treatment)
    #     check_is_binary(treatment)
    #     check_is_binary(y_true)
    y_true, treatment = np.array(y_true), np.array(treatment)

    cr_num = np.sum((y_true == 1) & (treatment == 0))  # Control Responders
    tn_num = np.sum((y_true == 0) & (treatment == 1))  # Treated Non-Responders

    # express an ideal uplift curve through y_true and treatment
    summand = y_true if cr_num > tn_num else treatment
    perfect_uplift = 2 * (y_true == treatment) + summand

    return uplift_curve(y_true, perfect_uplift, treatment)


def perfect_qini_curve(y_true, treatment, negative_effect=True):
    """Compute the perfect (optimum) Qini curve.

    For computing the area under the Qini Curve, see :func:`.qini_auc_score`.

    Args:
        y_true (1d array-like): Correct (true) binary target values.
        treatment (1d array-like): Treatment labels.
        negative_effect (bool): If True, optimum Qini Curve contains the negative effects
            (negative uplift because of campaign). Otherwise, optimum Qini Curve will not
            contain the negative effects.
    Returns:
        array (shape = [>2]), array (shape = [>2]): Points on a curve.

    See also:
        :func:`.qini_curve`: Compute Qini curve.

        :func:`.qini_auc_score`: Compute the area under the Qini curve.

        :func:`.plot_qini_curves`: Plot Qini curves from predictions..
    """

    check_consistent_length(y_true, treatment)
    #     check_is_binary(treatment)
    #     check_is_binary(y_true)
    n_samples = len(y_true)

    y_true, treatment = np.array(y_true), np.array(treatment)

    if not isinstance(negative_effect, bool):
        raise TypeError(f'Negative_effects flag should be bool, got: {type(negative_effect)}')

    # express an ideal uplift curve through y_true and treatment
    if negative_effect:
        x_perfect, y_perfect = qini_curve(
            y_true, y_true * treatment - y_true * (1 - treatment), treatment
        )
    else:
        ratio_random = (y_true[treatment == 1].sum() - len(y_true[treatment == 1]) *
                        y_true[treatment == 0].sum() / len(y_true[treatment == 0]))

        x_perfect, y_perfect = np.array([0, ratio_random, n_samples]), np.array([0, ratio_random, ratio_random])

    return x_perfect, y_perfect


def uplift_auc_score1(y_true, uplift, treatment):
    """Compute normalized Area Under the Uplift Curve from prediction scores.

    By computing the area under the Uplift curve, the curve information is summarized in one number.
    For binary outcomes the ratio of the actual uplift gains curve above the diagonal to that of
    the optimum Uplift Curve.

    Args:
        y_true (1d array-like): Correct (true) binary target values.
        uplift (1d array-like): Predicted uplift, as returned by a model.
        treatment (1d array-like): Treatment labels.

    Returns:
        float: Area Under the Uplift Curve.

    See also:
        :func:`.uplift_curve`: Compute Uplift curve.

        :func:`.perfect_uplift_curve`: Compute the perfect (optimum) Uplift curve.

        :func:`.plot_uplift_curve`: Plot Uplift curves from predictions.

        :func:`.qini_auc_score`: Compute normalized Area Under the Qini Curve from prediction scores.
    """

    check_consistent_length(y_true, uplift, treatment)
    #     check_is_binary(treatment)
    #     check_is_binary(y_true)
    y_true, uplift, treatment = np.array(y_true), np.array(uplift), np.array(treatment)

    x_actual, y_actual = uplift_curve(y_true, uplift, treatment)
    x_perfect, y_perfect = perfect_uplift_curve(y_true, treatment)
    x_baseline, y_baseline = np.array([0, x_perfect[-1]]), np.array([0, y_perfect[-1]])

    auc_score_baseline = auc(x_baseline, y_baseline)
    auc_score_perfect = auc(x_perfect, y_perfect) - auc_score_baseline
    auc_score_actual = auc(x_actual, y_actual) - auc_score_baseline

    return auc_score_actual / auc_score_perfect


# qini
def qini_auc_score1(y_true, uplift, treatment, negative_effect=True):
    """Compute normalized Area Under the Qini curve (aka Qini coefficient) from prediction scores.

    By computing the area under the Qini curve, the curve information is summarized in one number.
    For binary outcomes the ratio of the actual uplift gains curve above the diagonal to that of
    the optimum Qini curve.

    Args:
        y_true (1d array-like): Correct (true) binary target values.
        uplift (1d array-like): Predicted uplift, as returned by a model.
        treatment (1d array-like): Treatment labels.
        negative_effect (bool): If True, optimum Qini Curve contains the negative effects
            (negative uplift because of campaign). Otherwise, optimum Qini Curve will not contain the negative effects.

            .. versionadded:: 0.2.0

    Returns:
        float: Qini coefficient.

    See also:
        :func:`.qini_curve`: Compute Qini curve.

        :func:`.perfect_qini_curve`: Compute the perfect (optimum) Qini curve.

        :func:`.plot_qini_curves`: Plot Qini curves from predictions..

        :func:`.uplift_auc_score`: Compute normalized Area Under the Uplift curve from prediction scores.

    References:
        Nicholas J Radcliffe. (2007). Using control groups to target on predicted lift:
        Building and assessing uplift model. Direct Marketing Analytics Journal, (3):14–21, 2007.
    """

    # TODO: Add Continuous Outcomes
    check_consistent_length(y_true, uplift, treatment)
    #     check_is_binary(treatment)
    #     check_is_binary(y_true)
    y_true, uplift, treatment = np.array(y_true), np.array(uplift), np.array(treatment)

    x_actual, y_actual = qini_curve(y_true, uplift, treatment)
    x_perfect, y_perfect = perfect_qini_curve(y_true, treatment, negative_effect)
    x_baseline, y_baseline = np.array([0, x_perfect[-1]]), np.array([0, y_perfect[-1]])

    auc_score_baseline = auc(x_baseline, y_baseline)
    auc_score_perfect = auc(x_perfect, y_perfect) - auc_score_baseline
    auc_score_actual = auc(x_actual, y_actual) - auc_score_baseline
    print("qini_auc_score_perfect", auc_score_perfect)
    print("qini_auc_score_baseline", auc_score_baseline)
    print("qini_auc_score_actual", auc_score_actual)

    return auc_score_actual / auc_score_perfect


def uplift_at_k1(y_true, uplift, treatment, strategy, k=0.3):
    """Compute uplift at first k observations by uplift of the total sample.

    Args:
        y_true (1d array-like): Correct (true) binary target values.
        uplift (1d array-like): Predicted uplift, as returned by a model.
        treatment (1d array-like): Treatment labels.
        k (float or int): If float, should be between 0.0 and 1.0 and represent the proportion of the dataset
            to include in the computation of uplift. If int, represents the absolute number of samples.
        strategy (string, ['overall', 'by_group']): Determines the calculating strategy.

            * ``'overall'``:
                The first step is taking the first k observations of all test data ordered by uplift prediction
                (overall both groups - control and treatment) and conversions in treatment and control groups
                calculated only on them. Then the difference between these conversions is calculated.

            * ``'by_group'``:
                Separately calculates conversions in top k observations in each group (control and treatment)
                sorted by uplift predictions. Then the difference between these conversions is calculated



    .. versionchanged:: 0.1.0

        * Add supporting absolute values for ``k`` parameter
        * Add parameter ``strategy``

    Returns:
        float: Uplift score at first k observations of the total sample.

    See also:
        :func:`.uplift_auc_score`: Compute normalized Area Under the Uplift curve from prediction scores.

        :func:`.qini_auc_score`: Compute normalized Area Under the Qini Curve from prediction scores.
    """

    # TODO: checker all groups is not empty
    check_consistent_length(y_true, uplift, treatment)
    # check_is_binary(treatment)
    # check_is_binary(y_true)
    y_true, uplift, treatment = np.array(y_true), np.array(uplift), np.array(treatment)

    strategy_methods = ['overall', 'by_group']
    if strategy not in strategy_methods:
        raise ValueError(f'Uplift score supports only calculating methods in {strategy_methods},'
                         f' got {strategy}.'
                         )

    n_samples = len(y_true)
    order = np.argsort(uplift, kind='mergesort')[::-1]
    _, treatment_counts = np.unique(treatment, return_counts=True)
    n_samples_ctrl = treatment_counts[0]
    n_samples_trmnt = treatment_counts[1]

    k_type = np.asarray(k).dtype.kind

    if (k_type == 'i' and (k >= n_samples or k <= 0)
            or k_type == 'f' and (k <= 0 or k >= 1)):
        raise ValueError(f'k={k} should be either positive and smaller'
                         f' than the number of samples {n_samples} or a float in the '
                         f'(0, 1) range')

    if k_type not in ('i', 'f'):
        raise ValueError(f'Invalid value for k: {k_type}')

    if strategy == 'overall':
        if k_type == 'f':
            n_size = int(n_samples * k)
        else:
            n_size = k

        # ToDo: _checker_ there are observations among two groups among first k
        score_ctrl = y_true[order][:n_size][treatment[order][:n_size] == 0].mean()
        score_trmnt = y_true[order][:n_size][treatment[order][:n_size] == 1].mean()

    else:  # strategy == 'by_group':
        if k_type == 'f':
            n_ctrl = int((treatment == 0).sum() * k)
            n_trmnt = int((treatment == 1).sum() * k)

        else:
            n_ctrl = k
            n_trmnt = k

        if n_ctrl > n_samples_ctrl:
            raise ValueError(f'With k={k}, the number of the first k observations'
                             ' bigger than the number of samples'
                             f'in the control group: {n_samples_ctrl}'
                             )
        if n_trmnt > n_samples_trmnt:
            raise ValueError(f'With k={k}, the number of the first k observations'
                             ' bigger than the number of samples'
                             f'in the treatment group: {n_samples_ctrl}'
                             )

        score_ctrl = y_true[order][treatment[order] == 0][:n_ctrl].mean()
        score_trmnt = y_true[order][treatment[order] == 1][:n_trmnt].mean()

    return score_trmnt - score_ctrl


def get_loss_pos_neg(y_true, y_pred):
    loss = tf.compat.v1.losses.mean_squared_error(y_pred, y_true)
    return loss


def get_loss_shared(y_true, y_pred):
    loss = tf.compat.v1.losses.mean_squared_error(y_pred, y_true)
    return loss


embedding_dim = 32
seq_len = 10
batch_size = 4096
train_data_size = x_train.shape[0]
valid_data_size = x_val.shape[0]
Uplift = UpliftModel(embedding_dim=embedding_dim, seq_len=seq_len, batch_size=batch_size,
                     train_data_size=train_data_size, valid_data_size=valid_data_size,
                     train=[x_train, y_train, treatment_train], test=[x_val, y_val, treatment_val])
uplift_model = Uplift.model_train()

# uplift_model.load_weights('./epoch_lazada.h5')

base_test_data = []
treat_test_data = []
control_test_data = []

for col in features:
    base_test_data.append(x_test[col].to_numpy())

treat_test_data += base_test_data + [np.ones(x_test.shape[0], )]
control_test_data += base_test_data + [np.zeros(x_test.shape[0], )]
# [FLEX修改 6] 测试仍按原流程分别查询 T=1/0，输出 μ1−μ0。
# [FLEX] 所有模式使用相同预测批量。
print("PREDICT_TEST rows={} batch_size={}".format(len(y_test), CPM_PRED_BATCH_SIZE), flush=True)
res_1, _ = Uplift.prediction_model.predict(treat_test_data, batch_size=CPM_PRED_BATCH_SIZE, verbose=1)
_, res_0 = Uplift.prediction_model.predict(control_test_data, batch_size=CPM_PRED_BATCH_SIZE, verbose=1)
print((res_1 - res_0).shape)
uplift_auc = uplift_auc_score1(y_true=y_test, uplift=np.array(res_1 - res_0).reshape(1, -1)[0],
                               treatment=treatment_test)
qini_auc = qini_auc_score1(y_true=y_test, uplift=np.array(res_1 - res_0).reshape(1, -1)[0],
                           treatment=treatment_test)
uplift_at_k_auc = uplift_at_k1(y_true=y_test, uplift=np.array(res_1 - res_0).reshape(1, -1)[0],
                               treatment=treatment_test, strategy='overall', k=0.3)
print(uplift_auc)
print(qini_auc)
print(uplift_at_k_auc)

# [新增 S] 保存指标与运行对应关系，仍沿用附件的三个指标函数。
result = {"dataset": "lazada", "validation_source": "train_split",
          "test_used_for_validation": False, "aux": CPM_AUX, "layer_mode": CPM_LAYER_MODE, "seed": CPM_SEED,
          "test": {"n": int(len(y_test)), "auuc": float(uplift_auc),
                   "qini": float(qini_auc), "lift_at_30_overall": float(uplift_at_k_auc)},
          "implementation": CPM_IMPLEMENTATION, "response_activation": "softplus",
          "flex": Uplift.flex_metadata(), "gate": Uplift.gate_metadata(),
          "cross": Uplift.cross_metadata(), "auxiliary": Uplift.aux_metadata(),
          "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "checkpoint": str(Uplift.run_dir / "final.weights.h5"),
          "selection": "Final configured epoch; test evaluated after training"}
(Uplift.run_dir / "results.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print("RESULTS=" + json.dumps(result, ensure_ascii=False), flush=True)
