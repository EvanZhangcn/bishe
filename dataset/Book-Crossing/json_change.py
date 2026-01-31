import json

# 读取 Book-Crossing.item 文件，保存每本书的信息
book_info = {}
with open('Book-Crossing.item', 'r', encoding='utf-8') as item_file:
    next(item_file)
    for line in item_file:
        parts = line.strip().split('\t')
        if len(parts) == 5:
            ISBN, title, author, public_year, publisher = parts
            book_info[ISBN] = {"title": title,"author": author,"public_year": public_year,"publisher": publisher}

# 读取 Book-Crossing.inter 文件，处理用户交互记录
user_records = {}
with open('Book-Crossing.inter', 'r', encoding='utf-8') as inter_file:
    next(inter_file)
    for line in inter_file:
        parts = line.strip().split('\t')
        if len(parts) == 4:
            user_id, ISBN, rating = parts[:-1]
            if user_id not in user_records:
                user_records[user_id] = []
            # 根据 ISBN 从 book_info 获取详细信息
            if ISBN in book_info:
                user_records[user_id].append({"ISBN": ISBN,"rating": float(rating),**book_info[ISBN]  })

# 保存最终的用户交互记录到 JSON 文件
with open('../../llm_atributes/user_books.json', 'w', encoding='utf-8') as json_file:
    for user_id, books in user_records.items():
        json_record = {"user_id": user_id,"books": books}
        json.dump(json_record, json_file, ensure_ascii=False)
        json_file.write('\n')

print("JSON 文件生成完毕！")
