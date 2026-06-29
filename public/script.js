document.addEventListener('DOMContentLoaded', () => {
    const chatHistory = document.getElementById('chatHistory');
    const userInput = document.getElementById('userInput');
    const sendBtn = document.getElementById('sendBtn');
    const loadingIndicator = document.getElementById('loadingIndicator');


    // --- Chat Logic ---

    // Auto-resize textarea
    userInput.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight) + 'px';
        if (this.value === '') {
            this.style.height = 'auto';
        }
    });

    // Handle Enter key (Shift+Enter for new line)
    userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    sendBtn.addEventListener('click', sendMessage);

    function appendMessage(text, isUser, sources = null) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${isUser ? 'user-message' : 'system-message'}`;
        
        const avatarDiv = document.createElement('div');
        avatarDiv.className = 'avatar';
        avatarDiv.innerHTML = isUser ? '<i class="fa-solid fa-user"></i>' : '<i class="fa-solid fa-robot"></i>';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'content';
        
        if (isUser) {
            contentDiv.textContent = text;
        } else {
            // Render Markdown for system responses
            contentDiv.innerHTML = marked.parse(text);
            
            // Append sources if available
            if (sources && sources.trim() !== '') {
                const sourcesDiv = document.createElement('div');
                sourcesDiv.className = 'sources-box';
                
                const sourcesHtml = marked.parse(sources);
                sourcesDiv.innerHTML = `<strong>Sources:</strong>${sourcesHtml}`;
                contentDiv.appendChild(sourcesDiv);
            }
        }

        messageDiv.appendChild(avatarDiv);
        messageDiv.appendChild(contentDiv);
        
        chatHistory.appendChild(messageDiv);
        scrollToBottom();
    }

    function scrollToBottom() {
        chatHistory.scrollTo({
            top: chatHistory.scrollHeight,
            behavior: 'smooth'
        });
    }

    async function sendMessage() {
        const text = userInput.value.trim();
        if (!text) return;

        // Clear input
        userInput.value = '';
        userInput.style.height = 'auto';

        // Add user message to UI
        appendMessage(text, true);
        
        // Show loading state
        loadingIndicator.classList.remove('hidden');
        scrollToBottom();

        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ query: text })
            });

            const data = await response.json();
            loadingIndicator.classList.add('hidden');

            if (data.error) {
                appendMessage(`**Error:** ${data.error}`, false);
            } else {
                appendMessage(data.answer, false, data.sources);
            }
        } catch (error) {
            console.error('Error:', error);
            loadingIndicator.classList.add('hidden');
            appendMessage('**Connection Error:** Failed to reach the server. Please try again.', false);
        }
    }

});
