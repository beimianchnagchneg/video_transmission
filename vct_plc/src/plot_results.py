import matplotlib.pyplot as plt
import re
import os

def plot_results(input_path, output_path, lembda):
    file_path = input_path

    # 2. 初始化列表来存储坐标数据
    x_packet_loss = []
    y_psnr_plc = []

    # 3. 读取并解析文件
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                if not line.strip():
                    continue
                
                loss_match = re.search(r'packet_loss:\s*([\d\.]+)', line)
                psnr_match = re.search(r'PSNR PLC:\s*([\d\.]+)', line)
                
                if loss_match and psnr_match:
                    loss_val = float(loss_match.group(1))
                    psnr_val = float(psnr_match.group(1))
                    x_packet_loss.append(loss_val)
                    y_psnr_plc.append(psnr_val)

        # 4. 对数据进行排序
        sorted_data = sorted(zip(x_packet_loss, y_psnr_plc))
        x_packet_loss = [d[0] for d in sorted_data]
        y_psnr_plc = [d[1] for d in sorted_data]

        # 5. 绘制图表
        plt.figure(figsize=(10, 6))
        plt.plot(x_packet_loss, y_psnr_plc, 'o-', color='b', label='PSNR PLC vs Packet Loss/UVG')
        
        # 6. 添加图表细节
        plt.title('PSNR PLC Performance under Packet Loss', fontsize=14)
        plt.xlabel('Packet Loss', fontsize=12)
        plt.ylabel('PSNR PLC (dB)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()

        # 显示数值
        for x, y in zip(x_packet_loss, y_psnr_plc):
            plt.text(x, y, f'{y:.2f}', ha='center', va='bottom', fontsize=9)

        # ================= 修改部分开始 =================
        # 定义保存的文件名
        output_filename = os.path.join(output_path, f"psnr_plc_result_lembda_{lembda:.4f}.png")
        
        # 保存图片到当前脚本运行的目录
        plt.savefig(output_filename, dpi=300) 
        print(f"图表已成功保存为: {os.path.abspath(output_filename)}")
        # ================= 修改部分结束 =================

        # 7. 显示图表 (如果在服务器无界面环境下运行，可以将下面这行注释掉)
        # plt.show()

    except FileNotFoundError:
        print(f"错误：找不到文件 '{file_path}'")
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == '__main__':
    lembda_lists = [0.0025, 0.005, 0.01, 0.02, 0.04]
    base_path = '/home/std8/vct/src/evalute_results_new'
    for lembda in lembda_lists:
        input_path = f"test_result_lembda_{lembda}"
        input_path = os.path.join(base_path, input_path)
        input_path = os.path.join(input_path, "av_metrics.txt")
        output_path = base_path
        plot_results(input_path, output_path, lembda)
