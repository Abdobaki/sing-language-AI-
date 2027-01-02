import pyttsx3
import threading
import queue


class Speaker:
    def __init__(self):
        self.q = queue.Queue()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        # Initialize engine in the background thread
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)  # slightly slower than default

        while True:
            text = self.q.get()
            if text is None:
                break
            engine.say(text)
            engine.runAndWait()
            self.q.task_done()

    def speak(self, text):
        if text:
            self.q.put(text)

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=2)
