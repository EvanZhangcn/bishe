import pandas as pd
def count_unique_user_ids(file_path, column_name="user_id:token", sep="\t"):
    """
    统计 .inter 文件中指定列的不重复值数量

    Args:
        file_path (str): 文件路径
        column_name (str): 列名
        sep (str): 文件分隔符，默认为制表符

    Returns:
        None
    """
    import pandas as pd

    try:
        # 读取文件
        data = pd.read_csv(file_path, sep=sep)

        if column_name not in data.columns:
            print(f"Column '{column_name}' not found in the file.")
            return

        # 统计不重复的 user_id 数量
        unique_count = data[column_name].nunique()
        print(f"Total unique values in '{column_name}': {unique_count}")

    except FileNotFoundError:
        print(f"File not found: {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")


# 文件路径
#file_path = "Amazon_Video_Games/Amazon_Video_Games.item"
file_path = "BeerAdvocate/BeerAdvocate.item"
# 调用函数统计不重复的 user_id
count_unique_user_ids(file_path, column_name="brewer_id:token")
