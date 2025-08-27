import { createClient } from '@supabase/supabase-js';
import dotenv from 'dotenv';

dotenv.config({ path: process.env.NODE_ENV === 'production' ? '.env.production' : '.env' });

const supabaseUrl = process.env.SUPABASE_URL;
// Use the secret service key instead of the public anon key
const supabaseServiceKey = process.env.SUPABASE_SERVICE_KEY;

if (!supabaseUrl || !supabaseServiceKey) {
  throw new Error("Supabase URL and Service Key must be provided for the backend.");
}

// Initialize the client with the service role key
export const supabase = createClient(supabaseUrl, supabaseServiceKey);