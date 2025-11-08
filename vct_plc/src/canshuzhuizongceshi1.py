import tensorflow as tf
from transformer_layers import Transformer
from DFunctionalTransformer_plc import DFunctionalTransformer

def test_transformer_param_tracking():
    transformer = DFunctionalTransformer()
    # 构造一个假的输入
    x_1 = tf.random.normal([1, 8, 8, 192])  # (batch, seq_len, d_model)
    x_2 = tf.random.normal([4, 16, 768])
    transformer.forward_with_random_mask(latent_unquantized=x_1, encoded_patched=x_2, masked_ratio=None, training=True)  # 跑一次前向传播，变量就会被创建

    print("transformer.trainable_variables:")
    for v in transformer.trainable_variables:
        print("  ", v.name, v.shape)

    # print("\n手动遍历 transformer.layers 里的参数:")
    # for i, layer in enumerate(transformer.layers):
    #     print(f"  layer {i}:")
    #     for v in layer.trainable_variables:
    #         print("    ", v.name, v.shape)

    auto_count = len(transformer.trainable_variables)
    # manual_count = sum(len(layer.trainable_variables) for layer in transformer.layers)
    print(f"\n自动追踪参数数量: {auto_count}")
    # print(f"手动遍历参数数量: {manual_count}")

    if auto_count == 0:
        print("\n结论：Transformer.trainable_variables 没有追踪到 self.layers 里的参数。")
    # elif auto_count == manual_count:
    #     print("\n结论：Transformer.trainable_variables 能追踪到 self.layers 里的参数。")
    # else:
    #     print("\n结论：部分参数被追踪，部分未被追踪。")

if __name__ == "__main__":
    test_transformer_param_tracking()