from flask import Flask, render_template, request
import os
from werkzeug.utils import secure_filename
import label_image

def load_image(image):
    text = label_image.main(image)
    return text
#Hii
app = Flask(__name__)

@app.route('/')
@app.route('/first')
def first():
    return render_template('first.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/chart')
def chart():
    return render_template('chart.html')

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if 'file' not in request.files or request.files['file'].filename == '':
            return "No file uploaded", 400
        
        f = request.files['file']
        file_path = secure_filename(f.filename)
        f.save(file_path)w

        try:
            result = load_image(file_path)
            result = result.title()
            d = {
                "Vitamin A": " → Deficiency of vitamin A ...",
                "Vitamin B": " → Vitamin B12 deficiency ...",
                "Vitamin C": " → A condition caused by lack of vitamin C ...",
                "Vitamin D": " → Vitamin D deficiency can lead to ...",
                "Vitamin E": " → Vitamin E deficiency can cause ..."
            }

            if result in d:
                result = result + d[result]
            else:
                result = result + " → No information available for this vitamin."
            
            print(result)
            os.remove(file_path)
            return result

        except Exception as e:
            import traceback
            traceback.print_exc()
            return f"Prediction error: {e}", 500

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
