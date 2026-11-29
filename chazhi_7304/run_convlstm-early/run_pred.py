import subprocess
import sys
import os

def run_script(script_name):
    print(f"\n{'='*50}")
    print(f"🚀 开始执行: {script_name}")
    print(f"{'='*50}")
    
    # 获取当前主目录路径 (E:\bye\code\chazhi_7303)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 复制当前的环境变量，并将主目录加入 PYTHONPATH
    env = os.environ.copy()
    if 'PYTHONPATH' in env:
        env['PYTHONPATH'] = f"{current_dir};{env['PYTHONPATH']}"
    else:
        env['PYTHONPATH'] = current_dir

    # 运行脚本，传入修改后的环境变量
    result = subprocess.run([sys.executable, script_name], env=env)
    
    # 检查是否报错挂掉
    if result.returncode != 0:
        print(f"❌ 运行 {script_name} 时发生错误，停止后续执行。")
        sys.exit(result.returncode)
    else:
        print(f"✅ {script_name} 执行完毕！\n")

if __name__ == "__main__":
    # 把你想按顺序执行的脚本名放到这里
    scripts_to_run = [
        "run_convlstm-early\pred_txyz.py",
        "run_convlstm-early\pred_txyz_cov3.py",
        "run_convlstm-early\pred_txyz-l1loss.py",
        "run_convlstm-early\pred_txyz-mseloss.py"
    ]
    
    for script in scripts_to_run:
        run_script(script)
        
    print("🎉 所有任务均已执行完毕！")