import pyttsx3
import threading
import queue

class Speaker:
    def __init__(self):
        self.q = queue.Queue()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        
        self.last_spoken = ""
        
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
        if text and text != self.last_spoken:
            self.q.put(text)
            self.last_spoken = text

    def close(self):
        self.q.put(None)
