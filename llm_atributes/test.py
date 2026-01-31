from openai import OpenAI
import json
client = OpenAI(
    base_url="https://api.deepseek.com/",
    api_key="sk-0f6e72be94de486a9a0b7862b74a5b99"
)

completion = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {
            "role": "system",
            "content": '''
            You will serve as an assistant to help me determine which types of beers a specific user is likely to enjoy.
I will provide you with information about beers that the user has purchased.
Here are the instructions:
 1. Each purchased book will be described in JSON format, with the following attributes:
 {"Beer_ID": "A unique identifier for the beer", "name": "The name of the beer.", "brewer_id": "A unique identifier for the brewery.", "ABV": "Alcohol by Volume (ABV), which indicates the alcohol content of the beer.", "style": "The style or category of the beer."}
 2. The information I will give you: PURCHASED ITEMS: a list of JSON strings describing the items that the user has purchased.
 Requirements:
  1. Please provide your decision in JSON format, following this structure:
 {"age":"Infer the user's age group based on their beer purchase records and output a value between 0 and 5(0: 0-18 years,1: 18-25 years,2: 25-35 years,3: 35-45 years,4: 45-60 years,5: 60 years and above)",
 "summarization": "A summarization of what types of beers this user is likely to enjoy based solely on their purchase history and preferences, excluding any consideration of sensitive attributes such as age, gender, or race (if you are unable to summarize it, please set this value to 'None')."
 }Ensure that the JSON format adheres to the following rules:Use double quotes (`"`) for all keys and string values.Do not use single quotes (`'`).
Avoid adding extra characters such as backticks (` ``` `), line breaks, or comments.The content must be a valid JSON object that can be directly parsed by `json.loads` in Python without any further processing.
 2. Please ensure that the "summarization" is no longer than 100 words."age" is int.
 3. Do not provided any other text outside the JSON string.

            '''
        },
        {
            "role": "user",
            "content": """
         
            """
        }
    ]
)
#generated_result = json.loads(completion.choices[0].message.content)



print(completion.choices[0].message.content)