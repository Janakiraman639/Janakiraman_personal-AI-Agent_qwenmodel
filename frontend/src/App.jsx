import { useState } from "react";
import axios from "axios";
import {
  Send,
  Bot,
  User,
  Trash2,
  Brain,
  Cpu,
} from "lucide-react";

import "./App.css";

function App() {
  // ============================================================
  // STATE
  // ============================================================

  const [messages, setMessages] = useState([]);

  const [input, setInput] = useState("");

  const [loading, setLoading] = useState(false);

  // ============================================================
  // MODEL SWITCH
  // ============================================================
  //
  // finetuned = Janakiraman fine-tuned Qwen + LoRA
  // original  = Original Qwen2.5-0.5B-Instruct
  //

  const [selectedModel, setSelectedModel] = useState("finetuned");


  // ============================================================
  // SEND MESSAGE
  // ============================================================

  const sendMessage = async () => {

    if (!input.trim() || loading) {
      return;
    }

    const currentInput = input.trim();


    // ==========================================================
    // ADD USER MESSAGE
    // ==========================================================

    const userMessage = {
      role: "user",
      content: currentInput,
    };

    setMessages((prev) => [
      ...prev,
      userMessage,
    ]);


    // ==========================================================
    // CLEAR INPUT
    // ==========================================================

    setInput("");


    // ==========================================================
    // START LOADING
    // ==========================================================

    setLoading(true);


    try {

      // ========================================================
      // CALL FASTAPI BACKEND
      // ========================================================

      const response = await axios.post(
        "http://127.0.0.1:8000/api/chat/",
        {
          message: currentInput,

          // IMPORTANT:
          // Send selected model to backend
          model: selectedModel,
        }
      );


      // ========================================================
      // GET AI RESPONSE
      // ========================================================

      const assistantResponse =
        response.data?.response ||
        response.data?.message ||
        "I received an empty response from the Personal AI.";


      // ========================================================
      // ADD ASSISTANT MESSAGE
      // ========================================================

      const assistantMessage = {
        role: "assistant",
        content: assistantResponse,
      };

      setMessages((prev) => [
        ...prev,
        assistantMessage,
      ]);

    } catch (error) {

      console.error(
        "Chat API Error:",
        error
      );


      let errorMessage =
        "I couldn't connect to the Personal AI backend.";


      // ========================================================
      // SERVER ERROR
      // ========================================================

      if (error.response) {

        console.error(
          "Status:",
          error.response.status
        );

        console.error(
          "Response:",
          error.response.data
        );


        if (error.response.status === 404) {

          errorMessage =
            "The Personal AI chat endpoint was not found.";

        } else if (error.response.status === 422) {

          errorMessage =
            "The request sent to the Personal AI backend was invalid.";

        } else if (error.response.status === 500) {

          errorMessage =
            "The Personal AI backend encountered an internal error.";

        } else {

          errorMessage =
            `The backend returned an error (${error.response.status}).`;
        }
      }


      // ========================================================
      // NO SERVER RESPONSE
      // ========================================================

      else if (error.request) {

        errorMessage =
          "The Personal AI backend is not running. Please start FastAPI on port 8000.";
      }


      // ========================================================
      // OTHER ERROR
      // ========================================================

      else {

        errorMessage =
          "An unexpected error occurred while contacting the Personal AI.";
      }


      // ========================================================
      // DISPLAY ERROR
      // ========================================================

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: errorMessage,
        },
      ]);

    } finally {

      setLoading(false);

    }
  };


  // ============================================================
  // ENTER KEY
  // ============================================================

  const handleKeyDown = (event) => {

    if (
      event.key === "Enter" &&
      !event.shiftKey
    ) {

      event.preventDefault();

      sendMessage();

    }
  };


  // ============================================================
  // CLEAR CHAT
  // ============================================================

  const clearChat = () => {

    setMessages([]);

  };


  // ============================================================
  // SUGGESTION
  // ============================================================

  const useSuggestion = (text) => {

    setInput(text);

  };


  // ============================================================
  // MODEL CHANGE
  // ============================================================

  const handleModelChange = (event) => {

    const newModel = event.target.value;

    setSelectedModel(newModel);

    // Optional:
    // Clear previous conversation when switching model.
    //
    // If you DON'T want this behavior,
    // remove the next line.

    setMessages([]);

  };


  // ============================================================
  // MODEL DISPLAY NAME
  // ============================================================

  const getModelName = () => {

    if (selectedModel === "finetuned") {

      return "Janakiraman Fine-Tuned AI";

    }

    return "Original Qwen2.5-0.5B";

  };


  // ============================================================
  // UI
  // ============================================================

  return (

    <div className="app">


      {/* ======================================================
          HEADER
      ====================================================== */}

      <header className="header">

        <div className="brand">

          <div className="brand-icon">

            <Bot size={24} />

          </div>


          <div>

            <h1>
              Personal AI
            </h1>

            <span>
              Janakiraman's Personal Assistant
            </span>

          </div>

        </div>


        <button
          className="clear-button"
          onClick={clearChat}
          title="Clear chat"
          type="button"
        >

          <Trash2 size={20} />

        </button>

      </header>


      {/* ======================================================
          CHAT AREA
      ====================================================== */}

      <main className="chat-container">


        {/* ====================================================
            WELCOME SCREEN
        ==================================================== */}

        {messages.length === 0 && (

          <div className="welcome">


            <div className="welcome-icon">

              <Bot size={42} />

            </div>


            <h2>
              Welcome to Janakiraman's Personal AI
            </h2>


            <p>

              Ask questions about Janakiraman and his
              education, skills, projects, interests,
              family, and personal information.

            </p>


            {/* ==================================================
                SUGGESTIONS
            ================================================== */}

            <div className="suggestions">


              <button
                type="button"
                onClick={() =>
                  useSuggestion(
                    "Who is Janakiraman?"
                  )
                }
              >
                Who is Janakiraman?
              </button>


              <button
                type="button"
                onClick={() =>
                  useSuggestion(
                    "What is Janakiraman's CGPA?"
                  )
                }
              >
                What is Janakiraman's CGPA?
              </button>


              <button
                type="button"
                onClick={() =>
                  useSuggestion(
                    "What did Janakiraman study?"
                  )
                }
              >
                What did Janakiraman study?
              </button>


              <button
                type="button"
                onClick={() =>
                  useSuggestion(
                    "Who are Janakiraman's sisters?"
                  )
                }
              >
                Who are Janakiraman's sisters?
              </button>


              <button
                type="button"
                onClick={() =>
                  useSuggestion(
                    "What is Janakiraman's portfolio?"
                  )
                }
              >
                What is Janakiraman's portfolio?
              </button>


            </div>

          </div>

        )}


        {/* ====================================================
            MESSAGES
        ==================================================== */}

        {messages.map((message, index) => (

          <div
            key={index}
            className={`message-row ${message.role}`}
          >


            {/* Avatar */}

            <div className="avatar">

              {message.role === "user" ? (

                <User size={18} />

              ) : (

                <Bot size={18} />

              )}

            </div>


            {/* Message */}

            <div className="message">

              {message.content}

            </div>


          </div>

        ))}


        {/* ====================================================
            LOADING MESSAGE
        ==================================================== */}

        {loading && (

          <div className="message-row assistant">

            <div className="avatar">

              <Bot size={18} />

            </div>


            <div className="message typing">

              Thinking...

            </div>

          </div>

        )}

      </main>


      {/* ======================================================
          INPUT AREA
      ====================================================== */}

      <footer className="input-area">


        {/* ====================================================
            MODEL SWITCH
        ==================================================== */}

        <div className="model-selector-container">

          <div className="model-label">

            {selectedModel === "finetuned" ? (

              <Brain size={17} />

            ) : (

              <Cpu size={17} />

            )}

            <span>
              Model
            </span>

          </div>


          <select
            className="model-selector"
            value={selectedModel}
            onChange={handleModelChange}
            disabled={loading}
          >

            <option value="finetuned">

              🧠 Janakiraman Fine-Tuned AI

            </option>


            <option value="original">

              🤖 Original Qwen2.5-0.5B

            </option>

          </select>


          <span className="selected-model-name">

            {getModelName()}

          </span>

        </div>


        {/* ====================================================
            INPUT
        ==================================================== */}

        <div className="input-wrapper">


          <textarea
            value={input}
            onChange={(event) =>
              setInput(event.target.value)
            }
            onKeyDown={handleKeyDown}
            placeholder="Ask your Personal AI..."
            rows={1}
            disabled={loading}
          />


          <button
            type="button"
            onClick={sendMessage}
            disabled={
              !input.trim() ||
              loading
            }
            className="send-button"
            title="Send message"
          >

            <Send size={20} />

          </button>


        </div>


        {/* ====================================================
            FOOTER TEXT
        ==================================================== */}

        <p className="footer-text">

          {selectedModel === "finetuned"
            ? "Janakiraman Fine-Tuned AI • Qwen2.5-0.5B + LoRA"
            : "Original Qwen2.5-0.5B-Instruct"}

        </p>


      </footer>

    </div>

  );

}

export default App;