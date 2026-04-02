import time

import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.multiprocessing as mp
from torch_main import torch_main
def torch_main_process(rank, world_size, Begin, End, Step, device, mat, queue):
    # 计算每个进程负责的数据范围
    num_points = int((End - Begin) / Step)
    points_per_process = num_points // world_size
    start_point = rank * points_per_process
    end_point = start_point + points_per_process

    # 调用 torch_main 函数，处理部分数据
    Begin_process = Begin + start_point * Step
    End_process = Begin + end_point * Step
    print(f"Process {rank + 1}/{world_size}: Processing data from {Begin_process} to {End_process}.")
    # 在这里调用 torch_main 函数，处理部分数据
    result = torch_main(Begin_process, End_process, Step, device, mat)
    queue.put((rank, result))

def gpu_available():
    if torch.cuda.is_available():
         # 获取可用的 GPU 数量
         number_gpus = torch.cuda.device_count()
         if number_gpus > 1:
             # 如果有多个 GPU 可用，选择第二个 GPU
             print(f"Using {number_gpus} GPUs. ")
             d = 1
         else:
             # 如果只有一个 GPU 可用，选择该 GPU
             print("Using GPU.")
             d = 1
    else:
         # 如果没有可用的 GPU，则选择 CPU
        print("Using CPU.")
        d = 0
    return d

if __name__ == "__main__":
    start = time.time()
    if mp.get_start_method(allow_none=True) != 'spawn':
        mp.set_start_method('spawn')
    # 定义数据范围和步长
    Begin = 430e6
    End = 470e6
    Step = 0.1e6
    freq = np.arange(Begin, End, Step)
    mat = 'matlab6.mat'
    result_queue = mp.Queue()
    if gpu_available():
        num_gpus = torch.cuda.device_count()  # 设置要启动的进程数量
        num_processes = num_gpus  # 可根据需要调整
        processes = []  # 创建进程
        for rank in range(num_processes):
            process = mp.Process(target=torch_main_process, args=(rank, num_processes, Begin, End, Step, f"cuda:{rank}", mat, result_queue))
            processes.append(process)

        # 启动进程
        for process in processes:
            process.start()

        # 等待所有进程完成
        for process in processes:
            process.join()

        results = []
        while not result_queue.empty():
            result = result_queue.get()
            results.append(result)
        results = sorted(results, key=lambda x: x[0])
        # 提取排序后的结果
        results = [result[1] for result in results]

        results = np.array(results)
        results = results.reshape(-1)
        with open('result_and_time.txt', 'w') as file:
            file.write(f'Time: {time.time() - start}\n')
            file.write('Results:\n')
            np.savetxt(file, results, fmt='%f')
        plt.plot(freq, results, 'ro-')
        plt.xlabel('Frequency')
        plt.ylabel('Y_value')
        plt.title('Y_value vs Frequency')
        plt.show()
        print("All processes completed.")

    else:
        torch_main(Begin, End, Step, torch.device('cpu'), mat)
