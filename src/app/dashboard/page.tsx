import { redirect } from "next/navigation";

/** Bookmark alias — real student home is `/home`. Proxy also rewrites this. */
export default function DashboardAliasPage() {
  redirect("/home");
}
