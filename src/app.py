import gradio as gr
 
from page_reader import read_image
 
TITLE = "# GraphoMindAI"
DESCRIPTION = (
    "Распознавание рукописного текста по фотографии. "
    "Загрузите фото или сделайте снимок, выберите, что на нём, и нажмите «Распознать»."
)
HINT = (
    "**Подсказки:** «Слово» читает одно слово, «Строка» делит строку на слова, "
    "«Страница» сначала находит строки. Фото должно быть чётким, без бликов и теней, "
    "текст тёмный на светлом фоне, строки примерно горизонтальные."
)
MODES = {"Слово": "word", "Строка": "line", "Страница": "page"}
 
 
def predict(image, mode_label):
    if image is None:
        return "Сначала загрузите фото."
    try:
        return read_image(image, MODES[mode_label])
    except FileNotFoundError as error:
        return str(error)
 
 
def clear():
    return None, ""
 
 
with gr.Blocks() as demo:
    gr.Markdown(TITLE)
    gr.Markdown(DESCRIPTION)
 
    with gr.Row():
        image_in = gr.Image(
            type="pil",
            label="Фото рукописного текста",
            sources=["upload", "webcam"],
        )
        text_out = gr.Textbox(label="Распознанный текст", lines=8, interactive=False)
 
    mode_in = gr.Radio(list(MODES), value="Слово", label="Что на фото")
 
    with gr.Row():
        run_btn = gr.Button("Распознать", variant="primary")
        clear_btn = gr.Button("Очистить")
 
    gr.Markdown(HINT)
 
    run_btn.click(predict, inputs=[image_in, mode_in], outputs=text_out)
    clear_btn.click(clear, outputs=[image_in, text_out])
 
 
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())