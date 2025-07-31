from utils.speech_util import SpeechUtil

def main():
    """
    Main function to run the conversational AI loop.
    """
    speech_util = SpeechUtil()
    print("Conversational AI started. Say 'exit' to end the conversation.")

    while True:
        try:
            # Record and transcribe user's speech
            user_input = speech_util.record_and_transcribe(duration=5)
            print(f"You said: {user_input}")

            if "exit" in user_input.lower():
                response = "Goodbye!"
                print(f"AI said: {response}")
                speech_util.speak(response)
                break

            # Generate a simple response
            # In a real application, you would use a language model here.
            response = f"You said '{user_input}'. I am a simple echo bot."
            print(f"AI said: {response}")

            # Speak the response
            speech_util.speak(response)

        except KeyboardInterrupt:
            print("\nExiting conversational AI.")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            # Optionally, speak the error message
            # speech_util.speak("An error occurred. Please try again.")
            break

if __name__ == "__main__":
    main()
