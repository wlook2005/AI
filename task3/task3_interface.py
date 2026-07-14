from task3_invoke_model import predict_by_Langchain
from flask import Flask, request, jsonify
import logging
import os

app = Flask(__name__)

# 可选的接口访问令牌：设置 SERVICE_API_TOKEN 后，所有请求必须携带
# 请求头 `X-API-Token`，否则返回 401。
SERVICE_API_TOKEN = os.environ.get("SERVICE_API_TOKEN")

MAX_INPUT_LENGTH = 4000


@app.route('/get_symptom', methods=['POST'])
def get_dialogue_label():
    """
        接口名：/get_symptom
        请求body： {"user_input":"医生:嗓子红，现在不烧了，但有点咳嗽"}
        响应body：{"symptom":{'咽喉炎': '1','发热':'0','咳嗽','1'}}
    """
    if SERVICE_API_TOKEN and request.headers.get('X-API-Token') != SERVICE_API_TOKEN:
        return jsonify({'error': 'unauthorized'}), 401

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'request body must be a JSON object'}), 400

    user_input = data.get('user_input')
    if not isinstance(user_input, str) or not user_input.strip():
        return jsonify({'error': "'user_input' is required and must be a non-empty string"}), 400
    if len(user_input) > MAX_INPUT_LENGTH:
        return jsonify({'error': f"'user_input' exceeds {MAX_INPUT_LENGTH} characters"}), 400

    logging.info("received get_symptom request (%d chars)", len(user_input))

    try:
        label = predict_by_Langchain(user_input=user_input)
    except Exception:
        logging.exception("inference failed")
        return jsonify({'error': 'inference failed'}), 502

    return jsonify({'symptom': label})


if __name__ == '__main__':
    host = os.environ.get('SERVICE_HOST', '127.0.0.1')
    port = int(os.environ.get('SERVICE_PORT', '5001'))
    app.run(host=host, port=port)
