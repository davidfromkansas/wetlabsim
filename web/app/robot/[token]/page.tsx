// A shared robot's link (Share robot in the Playground). Signed in: your own Modal container opens
// your own locked copy of the scene, focused on that robot; you give it tasks with your own AI keys.
// Signed out: who shared what, and Start (Google sign-in), which comes back here.
import { currentUser } from "@clerk/nextjs/server";
import { after } from "next/server";
import { sharedRobot, upsertUser } from "@/lib/db";
import { GoToLab } from "../../go-to-lab";
import { StartButton } from "../../start-button";

export const dynamic = "force-dynamic";

export default async function SharedRobot({ params }: { params: Promise<{ token: string }> }) {
  const { token } = await params;
  const r = /^[\w-]{10,64}$/.test(token) ? await sharedRobot(token) : null;
  if (!r) {
    return <main><h1>This link doesn&apos;t work</h1><p className="sub">Ask whoever shared it for a new one.</p><p className="small"><a href="/">MuJoCo Playground</a></p></main>;
  }
  const user = await currentUser();
  if (user) {
    after(() => upsertUser({
      id: user.id,
      email: user.primaryEmailAddress?.emailAddress ?? "",
      name: [user.firstName, user.lastName].filter(Boolean).join(" "),
    }));
    return <GoToLab robot={token} />;
  }
  const who = r.owner_name.trim().split(" ")[0];
  return (
    <div className="land">
      <main className="land-hero">
        <div className="land-copy">
          <h1>{who ? `${who} shared a robot with you.` : "Someone shared a robot with you."}</h1>
          <p className="sub">Sign in to give {r.robot_name || "it"} tasks with your own AI. You get your own copy of the scene.</p>
          <StartButton returnTo={`/robot/${token}`} />
        </div>
        <div className="land-arm">
          <video src="/robot-loop.mp4" poster="/robot-loop.jpg" autoPlay loop muted playsInline preload="auto"
            aria-label="Wireframe of a Franka Panda robot arm putting an apple in a bowl, pouring from a bottle and tidying up on a glowing grid, on a loop" />
        </div>
      </main>
    </div>
  );
}
