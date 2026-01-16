import time
import sys

# 假设总任务量是 50
total_tasks = 50

print("正在处理任务，请稍候...")

for i in range(total_tasks):
    # 模拟一个耗时操作，比如处理一个文件
    time.sleep(0.1)

    # 计算当前的百分比
    progress = (i + 1) / total_tasks * 100
    
    # 创建进度条字符串
    # 比如，在 50 个字符的长度内显示进度
    bar_length = 50
    filled_length = int(bar_length * progress / 100)
    bar = '#' * filled_length + '-' * (bar_length - filled_length)
    
    # 组合成完整的输出字符串
    # \r 让光标回到行首，覆盖掉上一条输出
    # `end=""` 阻止 print 自动换行
    # `flush=True` 强制立即刷新输出缓冲区
    sys.stdout.write(f"\r进度: [{bar}] {progress:.2f}%")
    sys.stdout.flush()

print("\n任务完成！")


from rich.progress import Progress
import time

# 创建一个 Progress 对象，用作上下文管理器
with Progress() as progress:
    # 定义多个任务，每个任务对应一行进度条
    task1 = progress.add_task("[red]任务 1...", total=100)
    task2 = progress.add_task("[green]任务 2...", total=200)

    # 在循环中同时更新这两个任务的进度
    while not progress.finished:
        if not progress.tasks[0].finished:
            progress.update(task1, advance=0.5)
        if not progress.tasks[1].finished:
            progress.update(task2, advance=1.0)
        time.sleep(0.01)

