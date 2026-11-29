import sys
from pathlib import Path

# 添加项目根目录和 backend 目录到 Python 路径
project_root = Path(__file__).parent.parent
backend_path = project_root / "backend"
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(backend_path))

# 现在可以正确导入
from app.core.database import Base, engine
from app.models.microseism import Microseism  # 导入所有模型
from app.models.cad import CADFile, CADEntity  # 添加 CAD 模型导入

def init_database():
    """初始化数据库表"""
    print("🔄 开始创建数据库表...")
    try:
        # 打印将要创建的表
        print(f"📋 将创建以下表:")
        for table in Base.metadata.sorted_tables:
            print(f"  - {table.name}")
        
        Base.metadata.create_all(bind=engine)
        print("✅ 数据库表创建成功!")
        
        # 验证表是否创建
        print("\n🔍 验证已创建的表:")
        from sqlalchemy import inspect
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        for table in tables:
            print(f"  ✓ {table}")
            
    except Exception as e:
        print(f"❌ 数据库表创建失败: {e}")
        raise

if __name__ == "__main__":
    init_database()