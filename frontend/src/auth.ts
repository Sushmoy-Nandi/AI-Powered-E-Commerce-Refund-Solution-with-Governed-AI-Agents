import NextAuth from "next-auth";
import Keycloak from "next-auth/providers/keycloak";

/**
 * Layer 2: Auth.js Server-Side Token Proxy with Keycloak OIDC (PKCE)
 * Stores access token server-side and exposes only an HTTP-only session cookie to the browser.
 */
export const { handlers, signIn, signOut, auth } = NextAuth({
  providers: [
    Keycloak({
      clientId: process.env.KEYCLOAK_CLIENT_ID || "returnguard-web",
      clientSecret: process.env.KEYCLOAK_CLIENT_SECRET || "returnguard-secret",
      issuer: process.env.KEYCLOAK_ISSUER || "http://localhost:8080/realms/returnguard",
      checks: ["pkce", "state"],
    }),
  ],
  session: {
    strategy: "jwt",
  },
  callbacks: {
    async jwt({ token, account }) {
      if (account?.access_token) {
        token.accessToken = account.access_token;
      }
      return token;
    },
  },
});
