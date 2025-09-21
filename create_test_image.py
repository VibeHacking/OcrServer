from PIL import Image, ImageDraw, ImageFont
import os

# Create a simple test image with text
width = 800
height = 200
image = Image.new('RGB', (width, height), color='white')
draw = ImageDraw.Draw(image)

# Add some text
text = "Hello World! This is a test image for OCR."
text2 = "PaddleOCR v5 Mobile Model Testing"
text3 = "1234567890 - Numbers and Special Characters: @#$%"

# Try to use a basic font (Windows default font)
try:
    # Try to use Arial font on Windows
    font = ImageFont.truetype("C:\\Windows\\Fonts\\Arial.ttf", 36)
    font2 = ImageFont.truetype("C:\\Windows\\Fonts\\Arial.ttf", 28)
except:
    # Use default font if Arial is not available
    font = ImageFont.load_default()
    font2 = ImageFont.load_default()

# Draw text
draw.text((50, 30), text, fill='black', font=font)
draw.text((50, 80), text2, fill='blue', font=font2)
draw.text((50, 130), text3, fill='red', font=font2)

# Save the image
image.save('test_image.png')
print("Test image created: test_image.png")