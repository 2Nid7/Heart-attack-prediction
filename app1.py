from flask import *
import os
from werkzeug.utils import secure_filename
import label_image

import image_fuzzy_clustering as fem
import os
import secrets
from PIL import Image
from flask import url_for, current_app



def load_image(image):
    label, score = label_image.main(image)
    return label, score




def prepare_image(image, target):
    # if the image mode is not RGB, convert it
    if image.mode != "RGB":
        image = image.convert("RGB")

    # resize the input image and preprocess it
    image = image.resize(target)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = imagenet_utils.preprocess_input(image)

    # return the processed image
    return image




app = Flask(__name__)
model = None

UPLOAD_FOLDER = os.path.join(app.root_path ,'static','img')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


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

@app.route('/upload')
def upload():
    return render_template('index1.html')

@app.route('/success', methods=['POST'])
def success():
    if request.method == 'POST':
        i=request.form.get('cluster')
        f = request.files['file']
        fname, f_ext = os.path.splitext(f.filename)
        original_pic_path=save_img(f, f.filename)
        destname = 'em_img.jpg'
        fem.plot_cluster_img(original_pic_path,i)
    return render_template('success.html')

def save_img(img, filename):
    picture_path = os.path.join(current_app.root_path, 'static/images', filename)
    # output_size = (300, 300)
    i = Image.open(img)
    # i.thumbnail(output_size)
    i.save(picture_path)

    return picture_path



@app.route('/index')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def upload1():
    if request.method == 'POST':
        # Get the file from post request
        f = request.files['file']
        file_path = secure_filename(f.filename)
        f.save(file_path)
        # Make prediction
        label, score = load_image(file_path)
        
        # Convert detection result to lowercase for comparison
        label = label.lower()
        confidence_percent = round(score * 100, 2)
        
        # Format output into discrete risk levels requested by the professor
        if label.strip() == "normal":
            message = (f"Diagnosis: Level-0 (Low Risk) — {confidence_percent}% \n"
                       f"✅ Normal Fundus. No visual signs of elevated heart atack risk.")
        elif label.strip() == "hypertension":
            if score < 0.65:
                # Borderline / Moderate Confidence
                message = (f"Diagnosis: Level-1 (Moderate Risk) — {confidence_percent}% \n"
                           f"⚠️ Possible Hypertensive Retinopathy. \n"
                           f"Moderate signs of vascular damage detected. Heart attack risk is elevated; specialist review recommended.")
            else:
                # High Confidence
                message = (f"Diagnosis: Level-2 (High Risk) — {confidence_percent}% \n"
                           f"🔴 Severe Hypertensive Retinopathy. \n"
                           f"High Risk of Heart Attack and Stroke. Immediate consultation with a cardiologist is required.")
        else:
            message = f"Result: {label} ({confidence_percent}%)"
        
        print(message)
        os.remove(file_path)
        return message
    # If accessed by GET, render the upload/prediction page instead of returning None
    return render_template('index1.html')

if __name__ == '__main__':
    app.run()