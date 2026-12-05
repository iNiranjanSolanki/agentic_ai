import express from "express"
import dotenv from "dotenv"
import { GoogleGenAI } from "@google/genai"
import { ChatGoogleGenerativeAI } from "@langchain/google-genai"
import { ChatGroq } from "@langchain/groq"
import { Annotation, MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph"
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
dotenv.config()
const app = express()
const port = 5000
app.use(express.json())

//without Langchain

const ai = new GoogleGenAI({
    apiKey: process.env.GOOGLE_API_KEY
})

app.post("/gemini_ai", async (req, res) => {
    const { input } = req.body
    const response = await ai.models.generateContent({
        model: "gemini-3.5-flash",
        contents:input
    })

    return res.status(200).json({ "ai:": response.text })
})

//with langchain Gemini
const ChatGoogleGenAI = new ChatGoogleGenerativeAI({
    model: "gemini-3.8-flash"
})

app.post("/langchain-with-gemini", async (req, res) => {
    const { input } = req.body
    const response = await ChatGoogleGenAI.invoke(input)
    return res.status(200).json({ "ai:": response.text })
})

//with langchain groq
const ChatGroqGenAI = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0.7,   // Define seriousness of the response, 0.7 is a good balance between creativity and coherence
    maxTokens: 100,     //Useful for controlling the length of the response, 100 tokens is a reasonable limit for most queries 
    maxRetries: 2 // Helps to handle transient errors, retrying the request up to 2 times if it fails
})

app.post("/langchain-with-groq", async (req, res) => {
    const { input } = req.body
    const response = await ChatGroqGenAI.invoke(input)
    return res.status(200).json({ "ai:": response.text })
})

// Langraph with langchain and groq and without tools 

// Creating a state 
const State=Annotation.Root({
    prompts: Annotation,
    aiMessages: Annotation
})

// Creating a function for the state graph node to call the LLM
const callLLms =async(state)=>{
const response = await ChatGroqGenAI.invoke([
    {role : "system", content: "You are a helpful assistant."},
    {role : "user", content: state.prompts},
])
return { aiMessages: response.content }
}

// Creating a state graph
const graph1 = new StateGraph(State)
.addNode("agent", callLLms)
.addEdge("__start__", "agent")
.addEdge("agent", "__end__")
.compile()


// Creating an endpoint to invoke the state graph
app.post("/langgraph-with-groq", async (req, res) => {
    const { input } = req.body
    const response = await graph1.invoke({ prompts: input })
    return res.status(200).json({ "ai:": response })
})


//  Langraph with langchain and groq and tools

const tool = new TavilySearch({
    maxResults: 5,
    topic: "general",
});

const checkPointer = new MemorySaver()


const tools = [tool]
const toolNode = new ToolNode(tools)

const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0.7,
    maxTokens: 100,
    maxRetries: 2
}).bindTools(tools)



const callLLM = async (state) => {
    console.log("state:", state)

    const response = await llm.invoke([
        {
            role: "system",
            content: `You are Jarvis AI assistant Use conversation memory first.Only use tools when the answer requires external real-time information like: weather, news, web search, stock prices etc. Do NOT call tools for simple conversation,memory-based questions, greetings,or personal context`
        },
        ...state.messages
    ])

    return { messages: [response] }
}

const shouldContinue = async (state) => {
    const lastMessage = state.messages[state.messages.length - 1]
    if (lastMessage.tool_calls.length > 0) {
        return "tools"
    } else {
        return "__end__"
    }
}


const graph = new StateGraph(MessagesAnnotation)
    .addNode("agent", callLLM)
    .addNode("tools", toolNode)
    .addEdge("__start__", "agent")
    .addEdge("tools", "agent")
    .addConditionalEdges("agent", shouldContinue)
    .compile({ checkpointer: checkPointer })




app.post("/chat-with-groq-tools", async (req, res) => {
    const { input } = req.body

    const response = await graph.invoke(
        {
            messages: [
                {
                    role: "user",
                    content: input
                }
            ]
        },
        { configurable: { thread_id: "Niranjan" } }

    )
    console.log(response.messages)
    return res.status(200).json({ "ai:": response.messages[response.messages.length - 1].content })
})

app.get("/", (req, res) => {
    return res.json({ message: "hello from Niranjan's AI server" })
})

app.listen(port, () => {
    console.log("server started")
})