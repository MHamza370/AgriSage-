import os
import sqlite3
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, flash
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    tf = None
    TF_AVAILABLE = False
    print("Warning: TensorFlow is not installed. Model prediction will be disabled.")
from PIL import Image
import json
from werkzeug.security import generate_password_hash, check_password_hash
try:
    from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
    FLASK_LOGIN_AVAILABLE = True
except Exception:
    # Provide safe fallbacks so the app can run without flask-login installed.
    FLASK_LOGIN_AVAILABLE = False

    class UserMixin:
        pass

    def login_user(user):
        return False

    def login_required(f):
        return f

    def logout_user():
        return None

    class _AnonymousUser:
        is_authenticated = False
        username = None
        name = None
        email = None

    current_user = _AnonymousUser()
    LoginManager = None

# Initialize the Flask application
app = Flask(__name__)
# Secret key for session signing. In production, set this via environment variable.
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'change-this-secret-key')

# Define the folder to save uploaded images
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Authentication / Database (SQLite) setup ---
DATABASE = 'users.db'

login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)


class User(UserMixin):
    def __init__(self, id_, username, password_hash, name=None, email=None):
        self.id = id_
        self.username = username
        self.password_hash = password_hash
        self.name = name
        self.email = email

    @staticmethod
    def get(user_id):
        conn = sqlite3.connect(DATABASE)
        cur = conn.cursor()
        cur.execute('SELECT id, username, password_hash, name, email FROM users WHERE id = ?', (user_id,))
        row = cur.fetchone()
        conn.close()
        if row:
            return User(row[0], row[1], row[2], row[3], row[4])
        return None

    @staticmethod
    def find_by_username(username):
        conn = sqlite3.connect(DATABASE)
        cur = conn.cursor()
        cur.execute('SELECT id, username, password_hash, name, email FROM users WHERE username = ?', (username,))
        row = cur.fetchone()
        conn.close()
        if row:
            return User(row[0], row[1], row[2], row[3], row[4])
        return None


@login_manager.user_loader
def load_user(user_id):
    return User.get(user_id)


def init_db():
    """Initialize the SQLite database and create the users table if it doesn't exist."""
    conn = sqlite3.connect(DATABASE)
    cur = conn.cursor()
    # Create table with name and email columns. If table exists, we'll try to add missing columns.
    cur.execute(
        '''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            name TEXT,
            email TEXT
        )
        '''
    )
    # Ensure columns exist (safe for upgrades)
    cur.execute("PRAGMA table_info('users')")
    columns = [r[1] for r in cur.fetchall()]
    if 'name' not in columns:
        try:
            cur.execute("ALTER TABLE users ADD COLUMN name TEXT")
        except Exception:
            pass
    if 'email' not in columns:
        try:
            cur.execute("ALTER TABLE users ADD COLUMN email TEXT")
        except Exception:
            pass

    conn.commit()
    conn.close()


# Ensure DB exists on startup
init_db()

# --- IMPORTANT: Configure your model details here ---
# The path to your Keras model file. Make sure it's in the same directory as this script.
MODEL_PATH = 'model.keras'

# The size of the images your model expects as input.
IMAGE_SIZE = (224, 224)

# Load the trained model once when the application starts (if TensorFlow is available)
model = None
if TF_AVAILABLE:
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found at: {MODEL_PATH}")
        model = None
    else:
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading the model: {e}")
            model = None
else:
    model = None

# --- Load disease information from JSON file ---
def load_disease_info():
    try:
        with open('data/disease_info.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print("Error: 'disease_info.json' not found. Please create the file in the 'data' directory.")
        return {}

DISEASE_INFO = load_disease_info()
CLASS_NAMES = list(DISEASE_INFO.keys())

def preprocess_image(image_path):
    """
    Load and preprocess an image to be ready for the model.
    """
    try:
        img = Image.open(image_path)
        img = img.resize(IMAGE_SIZE)
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

# Add routes for the new pages
@app.route('/')
def home():
    """Renders the main landing page."""
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        name = request.form.get('name')
        email = request.form.get('email')

        if not username or not password:
            flash('Username and password are required.', 'danger')
            return render_template('register.html')

        # Check if user exists
        if User.find_by_username(username):
            flash('Username already taken. Choose another.', 'warning')
            return render_template('register.html')

        password_hash = generate_password_hash(password)
        conn = sqlite3.connect(DATABASE)
        cur = conn.cursor()
        try:
            cur.execute('INSERT INTO users (username, password_hash, name, email) VALUES (?, ?, ?, ?)', (username, password_hash, name, email))
            conn.commit()
            flash('Registration successful. Please log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            print('Error creating user:', e)
            flash('An error occurred. Try again.', 'danger')
            return render_template('register.html')
        finally:
            conn.close()

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.find_by_username(username)
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash('Logged in successfully.', 'success')
            next_page = request.args.get('next')
            return redirect(next_page or url_for('home'))
        else:
            flash('Invalid username or password.', 'danger')
            return render_template('login.html')

    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/about')
def about():
    """Renders the about page, which describes the project."""
    project_info = {
        'title': 'AgriSage (AI-based Tomato Leaf Disease Detection)',
        'description': 'This project explores the use of deep learning through CNN models to detect diseases in tomato plant leaves via image classification. The goal is to build a high-accuracy model and create a user-friendly website to help farmers and researchers quickly identify diseases, enabling timely action to reduce crop loss and improve agricultural productivity.',
        'aim': 'To develop an AI-based system using CNNs for detecting tomato leaf diseases and deploy it through a user-friendly website.',
        'objectives': [
            'Train a CNN model using an image dataset from Kaggle.',
            'Achieve high accuracy in disease classification.',
            'Create a simple web interface for practical use by farmers.'
        ],
        'methodology_summary': 'The project uses a secondary dataset from Kaggle to train and validate the model. The data is preprocessed (resizing, normalization, augmentation) and a CNN model is trained on it. The final model is deployed on a web interface for real-time disease detection.',
        'dataset_source': 'Kaggle (publicly available labeled dataset).'
    }
    return render_template('about.html', project=project_info)

@app.route('/diseases')
def disease_info():
    """Renders the page with information about each disease."""
    return render_template('disease_info.html', diseases=DISEASE_INFO)

# The prediction page now has its own route
@app.route('/predict', methods=['GET', 'POST'])
def predict_page():
    """
    Handles the prediction logic on a dedicated page.
    """
    prediction_result = None
    error = None
    
    # Require login to perform predictions
    if not current_user.is_authenticated:
        return redirect(url_for('login', next=request.path))

    if request.method == 'POST':
        if 'file' not in request.files:
            error = "No file part in the request."
        else:
            file = request.files['file']
            if file.filename == '':
                error = "No file selected."
            elif model is None:
                error = "Model could not be loaded. Please check the model file."
            elif file:
                try:
                    filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                    file.save(filename)
                    
                    processed_image = preprocess_image(filename)
                    
                    if processed_image is not None:
                        predictions = model.predict(processed_image)
                        predicted_index = np.argmax(predictions)
                        predicted_class = CLASS_NAMES[predicted_index]
                        
                        prediction_result = {
                            'class': predicted_class,
                            'confidence': round(predictions[0][predicted_index] * 100, 2)
                        }
                        
                        os.remove(filename)
                    else:
                        error = "Failed to process the image."

                except Exception as e:
                    prediction_result = {'error': f"An error occurred during prediction: {e}"}
        
        # Pass the result and error to the template
        return render_template('predict.html', result=prediction_result, error=error)

    # For GET requests, just render the empty page
    return render_template('predict.html')


if __name__ == '__main__':
    # Use FLASK_DEBUG=1 to enable debug mode locally. Default is off for safety.
    debug_env = os.environ.get('FLASK_DEBUG', '0')
    debug_mode = debug_env in ('1', 'true', 'True')
    app.run(debug=debug_mode)