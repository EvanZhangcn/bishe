from openai import OpenAI
import json
import time
import logging
# 初始化 OpenAI 客户端
client = OpenAI(api_key="your_api_key")  # 替换成您的实际 API 密钥

def generate_user_profiles(system_prompt_file, input_file, output_file, api_key, base_url="https://api.deepseek.com/", model="deepseek-chat"):
    # 读取系统提示语
    system_prompt = ""
    with open(system_prompt_file, 'r') as f:
        for line in f.readlines():
            system_prompt += line

    # 初始化 OpenAI 客户端
    client = OpenAI(
        base_url=base_url,
        api_key=api_key
    )
    logging.basicConfig(filename='error.log', level=logging.ERROR,
                        format='%(asctime)s - %(levelname)s - %(message)s')

    user_profiles = []

    with open(input_file, 'r', encoding="utf-8") as f:
        for line in f.readlines():
            try:
                # 尝试解析 JSON 数据
                data = json.loads(line)
                id = data['user_id']
                print(id)
                book = str(data)

                # 发送请求给 OpenAI，生成对话内容
                completion = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": book}]
                )

                # 提取生成的内容
                try:
                    generated_result = json.loads(completion.choices[0].message.content)
                except Exception as e:
                    # 如果 JSON 解析失败，尝试去除多余字符后解析
                    try:
                        generated_result = json.loads(completion.choices[0].message.content.replace('\n', '').strip()[7:-3])
                    except Exception as e:
                        # 如果仍然失败，记录错误并跳过当前行
                        logging.error(f"Failed to parse generated content for user_id {id}: {e}")
                        continue

                # 构建用户数据字典
                user_data = {id: generated_result['id']}
                user_profiles.append(user_data)

            except Exception as e:
                # 如果解析 JSON 或其他操作失败，记录错误并跳过当前行
                logging.error(f"Error processing line: {line.strip()} - {e}")
    with open(output_file, 'w') as f:
        for profile in user_profiles:
            f.write(json.dumps(profile) + '\n')

    return user_profiles


# 使用示例
system_prompt_file = 'inactive_system_prompt.txt'
input_file = 'inactive_user_prompts.txt'
output_file = 'inactive_user_profiles.json'
api_key = "sk-0f6e72be94de486a9a0b7862b74a5b99"  # 请替换成您的实际 API 密钥
start_time=time.time()
generate_user_profiles(system_prompt_file, input_file, output_file, api_key)
end_time = time.time()
execution_time = end_time - start_time
print(execution_time)
