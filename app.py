from flask import Flask, render_template, request, jsonify
from spam_model import SpamDetectorModel
from config import config
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
env = os.environ.get('FLASK_ENV', 'development')
app.config.from_object(config[env])

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_PATH'], exist_ok=True)

spam_detector = SpamDetectorModel(model_path=app.config['MODEL_PATH'])

if not os.path.exists(os.path.join(app.config['MODEL_PATH'], app.config['MODEL_FILE'])):
    logger.info("Training spam detection model...")
    spam_detector.train()
else:
    logger.info("Loading pre-trained model...")
    spam_detector.load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'email' not in data:
            return jsonify({'error': 'No email text provided', 'success': False}), 400

        email_text = data['email'].strip()
        if not email_text:
            return jsonify({'error': 'Email text cannot be empty', 'success': False}), 400

        result = spam_detector.predict(email_text)
        return jsonify({
            'success': True,
            'prediction': result['prediction'],
            'confidence': round(result['confidence'], 2),
            'spam_probability': round(result['spam_probability'], 2),
            'ham_probability': round(result['ham_probability'], 2),
            'email_length': len(email_text),
            'word_count': len(email_text.split())
        })
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/info', methods=['GET'])
def get_info():
    return jsonify({
        'model_type': 'Multinomial Naive Bayes',
        'vectorizer': 'TF-IDF',
        'max_features': 1000,
        'status': 'Ready',
        'version': '1.0'
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': spam_detector.model is not None})

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(error):
    logger.error(f"Server error: {error}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=app.config['DEBUG'], use_reloader=True)
