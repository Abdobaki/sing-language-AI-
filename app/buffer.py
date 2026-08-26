import time

class SpellerBuffer:
    def __init__(self, debounce_time=1.0, space_time=2.0):
        self.debounce_time = debounce_time
        self.space_time = space_time
        
        self.current_sentence = ""
        self.current_word = ""
        
        self.last_letter = ""
        self.letter_start_time = 0
        
        self.last_seen_time = time.time()
        self.space_added = False
        
        self.last_delete_time = 0

    def process(self, letter, is_hand_visible, are_hands_crossed=False):
        now = time.time()
        
        # 1. Handle Delete (Crossed Hands)
        if are_hands_crossed:
            if now - self.last_delete_time > 1.5:  # Cooldown for delete
                if len(self.current_word) > 0:
                    self.current_word = self.current_word[:-1]
                elif len(self.current_sentence) > 0:
                    self.current_sentence = self.current_sentence[:-1]
                self.last_delete_time = now
                self.last_letter = ""  # Reset tracking
            return self.get_full_text()

        # 2. Handle Space (Hand out of frame)
        if not is_hand_visible:
            if not self.space_added and (now - self.last_seen_time > self.space_time):
                if self.current_word:
                    self.current_sentence += self.current_word + " "
                    self.current_word = ""
                self.space_added = True
            
            # Reset letter tracking when hand is gone
            self.last_letter = ""
            return self.get_full_text()

        # Hand is visible
        self.last_seen_time = now
        self.space_added = False

        if letter == "?" or letter == "":
            self.last_letter = ""
            return self.get_full_text()

        # 3. Handle Full Words (e.g., Hello, Yes, No)
        if len(letter) > 1:
            if letter != self.last_letter:
                self.last_letter = letter
                self.letter_start_time = now
            elif now - self.letter_start_time > self.debounce_time:
                # Add full word directly to sentence
                if self.current_word:
                    self.current_sentence += self.current_word + " "
                    self.current_word = ""
                self.current_sentence += letter + " "
                self.last_letter = ""  # Reset so it doesn't repeat immediately
            return self.get_full_text()

        # 4. Handle Single Letters
        if letter != self.last_letter:
            self.last_letter = letter
            self.letter_start_time = now
        elif now - self.letter_start_time > self.debounce_time:
            self.current_word += letter
            self.last_letter = ""  # Reset so it doesn't repeat immediately
            
        return self.get_full_text()
        
    def get_full_text(self):
        return self.current_sentence + self.current_word

    def clear(self):
        self.current_sentence = ""
        self.current_word = ""
        self.last_letter = ""
