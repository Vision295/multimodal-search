# file: async_app.py
import os
from quart import Quart, request, render_template_string, send_file
from regex import W
from retriever import Retriever, TextDataBase, ImageDataBase
from pymilvus import connections
from PIL import Image
import io

app = Quart(__name__)

# HTML template with two forms: one for text, one for image upload
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Async WebApp</title>
</head>
<body>
    <h2>Search by Text</h2>
    <form method="post" action="/" enctype="multipart/form-data">
        <input type="text" name="user_text" placeholder="Type something..." required>
        <input type="submit" value="Search">
    </form>

    <h2>Upload an Image</h2>
    <form method="post" action="/upload" enctype="multipart/form-data">
        <input type="file" name="image_file" accept="image/*" required>
        <input type="submit" value="Upload">
    </form>

    {% if response %}
        <h3>Response:</h3>
        <p>{{ response }}</p>
    {% endif %}

    {% if images %}
        <h3>Top Images:</h3>
        {% for img in images %}
            <img src="/images/{{ img }}" width="200" style="margin-right: 10px;">
        {% endfor %}
    {% endif %}
</body>
</html>
"""

# Route to serve images from the dataset folder
@app.route("/images/<filename>")
async def serve_image(filename):
    file_path = os.path.join("data/database/images", filename)
    return await send_file(file_path)

def get_text_path(filename):
    return os.path.join("data/database/texts", filename)
# Main route for text search
@app.route("/", methods=["GET", "POST"])
async def index():
    response = None
    images = None

    if request.method == "POST":
        form = await request.form
        user_text = form.get("user_text", "").strip()

        if user_text:
            response = f"You entered (async): {user_text}"
            output = await retriever.searchForImage(user_text)

            if output:
                ids, distances = output

                # Map top 3 IDs to image filenames
                images = [str(i).zfill(6) + ".jpg" for i in ids[:3]]
            else:
                response += " No results found."
        else:
            response = "No text provided — please type something."

    return await render_template_string(HTML_PAGE, response=response, images=images)

# New route to handle image uploads
@app.route("/upload", methods=["POST"])
async def upload_image():
    form = await request.form
    image_file = (await request.files).get("image_file")

    if image_file:
        # Just get the image; do nothing else
        filename = image_file.filename
        response = f"Received image: {filename}\n"

        # Convert FileStorage to PIL.Image
        image_bytes = image_file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        output = await retriever.searchForQuery(image)

        if output:
            ids, distances = output

            # Map top 3 IDs to image filenames
            texts = [str(i).zfill(6) + ".txt" for i in ids[:3]]
            for i in texts:
                  with open(get_text_path(i), "r") as f:
                        response += "   ".join(f.readlines()) + "\n"

    else:
        response = "No image uploaded."

    return await render_template_string(HTML_PAGE, response=response, images=None)

# Main
if __name__ == "__main__":
    # Connect to Milvus
    connections.connect("default", host="localhost", port="19530")

    # Initialize DB and Retriever
    textDB = TextDataBase()
    imageDB = ImageDataBase()
    retriever = Retriever(imageDB, textDB, "openai/clip-vit-base-patch32")

    print("Server starting...")
    app.run(debug=True)
