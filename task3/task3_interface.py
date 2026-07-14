from task3_invoke_model import (
    predict_by_Langchain,
    ModelInvocationError,
    ModelResponseError,
)
from flask import Flask, request, jsonify
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

@app.route('/get_symptom', methods=['POST'])
def get_dialogue_label():
    """
        接口名：/get_symptom
        请求body： {"user_input":"医生:嗓子红，现在不烧了，但有点咳嗽"}
        响应body：{"symptom":{'咽喉炎': '1','发热':'0','咳嗽','1'}}
    """
    data = request.get_json(silent=True)
    logger.info("收到请求: %s", data)
    if not isinstance(data, dict):
        return jsonify({'error': '请求体必须是合法的 JSON 对象'}), 400

    user_input = data.get('user_input')
    if not user_input:
        return jsonify({'error': "缺少必填字段 'user_input'"}), 400

    try:
        label = predict_by_Langchain(user_input=user_input)
    except ModelInvocationError as exc:
        logger.exception("模型推理调用失败")
        return jsonify({'error': str(exc)}), 502
    except ModelResponseError as exc:
        logger.exception("模型返回内容解析失败")
        return jsonify({'error': str(exc)}), 502

    logger.info("推理结果：%s", label)
    return jsonify({'symptom': label})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
