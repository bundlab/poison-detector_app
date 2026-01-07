from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.graphics.texture import Texture
import tensorflow.lite as tflite
import cv2
import numpy as np
from kivy.uix.filechooser import FileChooserIconView

# Load TFLite model
interpreter = tflite.Interpreter(model_path="food_detector.tflite")
interpreter.allocate_tensors()

class PoisonDetectorApp(App):
    def build(self):
        self.layout = BoxLayout(orientation='vertical', spacing=10, padding=10)

        # Image Widget
        self.img = Image(size_hint=(1, 0.5))
        self.layout.add_widget(self.img)

        # File Picker
        self.file_chooser = FileChooserIconView(size_hint=(1, 0.3))
        self.file_chooser.bind(on_selection=self.load_image)
        self.layout.add_widget(self.file_chooser)

        # Analyze Button
        self.button = Button(text="Analyze Food", size_hint=(1, 0.1))
        self.button.bind(on_press=self.analyze_food)
        self.layout.add_widget(self.button)

        # Result Label
        self.result_label = Label(text="Select an image to analyze", size_hint=(1, 0.1))
        self.layout.add_widget(self.result_label)

        return self.layout

    def load_image(self, chooser, selection):
        if selection:
            self.image_path = selection[0]
            img = cv2.imread(self.image_path)
            img = cv2.resize(img, (224, 224))
            buf = cv2.flip(img, 0).tobytes()
            texture = Texture.create(size=(224, 224), colorfmt="rgb")
            texture.blit_buffer(buf, colorfmt="rgb", bufferfmt="ubyte")
            self.img.texture = texture

    def analyze_food(self, instance):
        if hasattr(self, 'image_path'):
            img = cv2.imread(self.image_path)
            img = cv2.resize(img, (224, 224))
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)

            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            interpreter.set_tensor(input_details[0]['index'], img)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])

            result = "Poisoned" if output_data[0][0] > 0.5 else "Safe"
            confidence = output_data[0][0] * 100 if result == "Poisoned" else (1 - output_data[0][0]) * 100
            self.result_label.text = f"Result: {result} ({confidence:.2f}%)"
        else:
            self.result_label.text = "Please select an image first."

if __name__ == "__main__":
    PoisonDetectorApp().run()