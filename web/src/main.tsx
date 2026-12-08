import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, Link, RouterProvider } from "react-router";
import "./styles/app.css";
import Shell from "./components/Shell";
import { Empty } from "./components/ui";
import { RunProvider } from "./lib/run";
import Floor from "./routes/Floor";
import Incidents from "./routes/Incidents";
import IncidentDetail from "./routes/IncidentDetail";
import EventDetail from "./routes/EventDetail";
import Ask from "./routes/Ask";
import AgentsScreen from "./routes/Agents";
import Scoreboard from "./routes/Scoreboard";
import HowScreen from "./routes/How";

function NotFound() {
  return <Empty title="Page not found">There is no screen at this address. <Link className="linkish" to="/">Back to the floor</Link></Empty>;
}

const router = createBrowserRouter([
  {
    path: "/",
    element: <Shell />,
    children: [
      { index: true, element: <Floor /> },
      { path: "incidents", element: <Incidents /> },
      { path: "incidents/:id", element: <IncidentDetail /> },
      { path: "events/:id", element: <EventDetail /> },
      { path: "ask", element: <Ask /> },
      { path: "agents", element: <AgentsScreen /> },
      { path: "scoreboard", element: <Scoreboard /> },
      { path: "how", element: <HowScreen /> },
      { path: "how/:chapter", element: <HowScreen /> },
      { path: "*", element: <NotFound /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <RunProvider><RouterProvider router={router} /></RunProvider>
  </StrictMode>,
);
