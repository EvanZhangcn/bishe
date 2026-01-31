def count_inter_records_with_header(file_path):
    """
    统计 .inter 文件中的交互记录条数，忽略表头
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            # 跳过表头行，计算记录数
            record_count = sum(1 for _ in file) - 1
        print(f"Total number of interaction records (excluding header): {record_count}")
    except FileNotFoundError:
        print(f"File not found: {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

# 调用函数统计记录
file_path="Book-Crossing/Book-Crossing.item"
count_inter_records_with_header(file_path)
